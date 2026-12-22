"""Native SentenceTransformers v6 bi-encoder & cross-encoder training runner.

Wraps ``SentenceTransformerTrainer`` and ``CrossEncoderTrainer`` cleanly with Actuator's
pinned model resolution, PEFT LoRA integration, Matryoshka loss wrapping, rolling
checkpoints / resume, Stop-and-Keep signal handling, peak VRAM tracking, and in-process
paired Before/After evaluation.
"""

from __future__ import annotations

import importlib.util
import math
import os
import signal
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.embed import EMBED_LOSSES, RERANK_LOSSES, EmbedRunResult
from actuator.adapters.embed.eval import (
    _extract_retrieval_fields,
    _extract_scored_fields,
    _is_scored_rows,
    score_cross_encoder_rows,
    score_embedding_rows,
)
from actuator.errors import CODES, ActuatorRefusal


def refuse_unavailable_embed(recipe: Any) -> None:
    """Refuse pre-spend when ``sentence-transformers`` or its training dependencies are missing."""
    missing: list[str] = []
    for mod, pkg in (
        ("torch", "torch"),
        ("sentence_transformers", "sentence-transformers"),
        ("datasets", "datasets"),
        ("accelerate", "accelerate"),
    ):
        if importlib.util.find_spec(mod) is None:
            missing.append(pkg)
    if missing:
        names = ", ".join(missing)
        raise ActuatorRefusal(
            f"transform.kind: {recipe.transform.kind} requires the optional [embed] extra "
            f"(missing: {names}). Install with `pip install 'actuator-train[embed]'` "
            "(or install the Embeddings & Rerankers add-on in Studio). Nothing was run.",
            code=CODES.addon_missing,
            facts={"addon": "embed", "missing": missing, "kind": recipe.transform.kind},
        )
    if recipe.lora is not None and importlib.util.find_spec("peft") is None:
        raise ActuatorRefusal(
            f"transform.kind: {recipe.transform.kind} with lora requires `peft`. "
            "Install with `pip install 'actuator-train[embed]'`. Nothing was run.",
            code=CODES.addon_missing,
            facts={"addon": "embed", "missing": ["peft"], "kind": recipe.transform.kind},
        )


def _select_device_and_dtype(recipe: Any) -> tuple[str, bool, bool]:
    """Return ``(device, bf16, fp16)`` matching Actuator's hardware and CPU precision rules."""
    import torch

    settings = recipe.trainer_settings
    declared_device = getattr(settings, "device", None)
    if declared_device:
        device = str(declared_device)
    elif torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    declared_dtype = str(getattr(settings, "dtype", None) or "").strip().lower()
    if declared_dtype in ("bfloat16", "bf16"):
        return device, True, False
    if declared_dtype in ("float16", "fp16"):
        return device, False, True
    if declared_dtype in ("float32", "fp32"):
        return device, False, False

    if device.startswith("cuda") and torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return device, True, False
        return device, False, True
    # CPU and MPS default to float32 for numerical stability and speed
    return device, False, False


def _resolve_model_source(model_spec: str) -> tuple[str, str | None, bool]:
    """Return ``(model_id_or_path, revision, local_files_only)``."""
    from actuator.recipes.schema import hub_source

    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    path = Path(model_spec).expanduser()
    if path.exists():
        return str(path.resolve()), None, offline
    source, revision = hub_source(model_spec)
    return source, revision, offline


def _build_embed_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    kind: str,
    loss_name: str,
    query_prefix: str = "",
    document_prefix: str = "",
) -> tuple[Any, str]:
    """Build a Hugging Face ``datasets.Dataset`` aligned with ``sentence-transformers`` v6 losses."""
    from datasets import Dataset

    scored = _is_scored_rows(rows)
    if kind == "rerank":
        if scored:
            if loss_name in ("cmnrl", "mnrl", "margin_mse", "lambda", "listnet"):
                raise ActuatorRefusal(
                    f"Reranker loss {loss_name!r} requires retrieval pairs/triplets "
                    "(query + positive + negative) or listwise rankings, not binary/scalar "
                    "(query, document, label) pairs. Use --embed-loss bce or mse (or auto).",
                    code=CODES.refused,
                )
            records = []
            for row in rows:
                q, doc, label = _extract_scored_fields(row)
                if q and doc:
                    records.append(
                        {
                            "query": query_prefix + q,
                            "document": document_prefix + doc,
                            "label": float(label),
                        }
                    )
            return Dataset.from_list(records), "scored"
        # Retrieval pairs/triplets for reranking
        if loss_name in ("margin_mse", "lambda", "listnet"):
            raise ActuatorRefusal(
                f"Reranker loss {loss_name!r} requires pre-computed teacher margin scores or "
                "listwise document score arrays. For (query, positive[, negative]) pairs use "
                "--embed-loss cmnrl, mnrl, or bce (or auto).",
                code=CODES.refused,
            )
        if loss_name in ("bce", "mse"):
            # Expand triplets into labeled binary pairs for BCE/MSE
            records = []
            parsed = [_extract_retrieval_fields(r) for r in rows]
            all_pos = [p for _, p, _ in parsed if p]
            for idx, (q, pos, negs) in enumerate(parsed):
                if not q or not pos:
                    continue
                records.append(
                    {"query": query_prefix + q, "document": document_prefix + pos, "label": 1.0}
                )
                neg_list = (
                    negs
                    if negs
                    else [all_pos[(idx + 1) % len(all_pos)]]
                    if len(all_pos) > 1
                    else []
                )
                for neg in neg_list:
                    records.append(
                        {"query": query_prefix + q, "document": document_prefix + neg, "label": 0.0}
                    )
            return Dataset.from_list(records), "scored"
        # Ranking losses (cmnrl/mnrl) support 0, 1, or multiple hard negative columns without dropping rows
        parsed_rows = [
            (q, pos, negs)
            for q, pos, negs in (_extract_retrieval_fields(r) for r in rows)
            if q and pos
        ]
        min_negs = min((len(negs) for _, _, negs in parsed_rows), default=0)
        records = []
        for q, pos, negs in parsed_rows:
            item: dict[str, Any] = {"query": query_prefix + q, "positive": document_prefix + pos}
            if min_negs == 1:
                item["negative"] = document_prefix + negs[0]
            elif min_negs > 1:
                for k in range(min_negs):
                    item[f"negative_{k + 1}"] = document_prefix + negs[k]
            records.append(item)
        return Dataset.from_list(records), ("triplet" if min_negs >= 1 else "pair")

    # Bi-encoder (`embed`)
    if scored:
        if loss_name in ("mnrl", "cached_mnrl", "triplet", "gist"):
            raise ActuatorRefusal(
                f"Embedding loss {loss_name!r} requires retrieval pairs/triplets "
                "(query + positive[, negative]), not scored similarity pairs. "
                "Use --embed-loss cosent, angle, or cosine (or auto).",
                code=CODES.refused,
            )
        records = []
        for row in rows:
            a, b, score = _extract_scored_fields(row)
            if a and b:
                records.append(
                    {
                        "sentence1": query_prefix + a,
                        "sentence2": document_prefix + b,
                        "score": float(score),
                    }
                )
        return Dataset.from_list(records), "scored"

    if loss_name in ("cosent", "angle", "cosine"):
        raise ActuatorRefusal(
            f"Embedding loss {loss_name!r} requires scored similarity pairs (with a numeric "
            "'score' or 'label' column), not unlabeled retrieval pairs. Use --embed-loss mnrl "
            "or cached_mnrl (or auto).",
            code=CODES.refused,
        )
    parsed_rows = [
        (q, pos, negs) for q, pos, negs in (_extract_retrieval_fields(r) for r in rows) if q and pos
    ]
    min_negs = min((len(negs) for _, _, negs in parsed_rows), default=0)
    if loss_name == "triplet" and min_negs < 1:
        raise ActuatorRefusal(
            "Embedding loss 'triplet' requires a hard 'negative' on every row; some rows have none. "
            "Add a 'negative' column or use --embed-loss mnrl / cached_mnrl.",
            code=CODES.refused,
        )
    records = []
    for q, pos, negs in parsed_rows:
        item = {"anchor": query_prefix + q, "positive": document_prefix + pos}
        if min_negs == 1:
            item["negative"] = document_prefix + negs[0]
        elif min_negs > 1:
            for k in range(min_negs):
                item[f"negative_{k + 1}"] = document_prefix + negs[k]
        records.append(item)
    return Dataset.from_list(records), ("triplet" if min_negs >= 1 else "pair")


def _resolve_loss_name(kind: str, requested: str, data_mode: str) -> str:
    req = (requested or "auto").strip().lower()
    if kind == "rerank":
        if req == "auto":
            return "bce" if data_mode == "scored" else "cmnrl"
        if req not in RERANK_LOSSES:
            raise ActuatorRefusal(
                f"Unknown reranker loss {req!r}. Supported: {', '.join(RERANK_LOSSES)}.",
                code=CODES.refused,
            )
        return req
    if req == "auto":
        return "cosent" if data_mode == "scored" else "cached_mnrl"
    if req not in EMBED_LOSSES:
        raise ActuatorRefusal(
            f"Unknown embedding loss {req!r}. Supported: {', '.join(EMBED_LOSSES)}.",
            code=CODES.refused,
        )
    return req


def _build_embed_loss(
    model: Any,
    *,
    kind: str,
    loss_name: str,
    mini_batch_size: int,
    matryoshka_dims: Sequence[int],
    guide_model: str | None = None,
    guide_kwargs: Mapping[str, Any] | None = None,
) -> Any:
    if kind == "rerank":
        from sentence_transformers.cross_encoder import losses as ce_losses

        if loss_name == "bce":
            return ce_losses.BinaryCrossEntropyLoss(model)
        if loss_name == "cmnrl":
            return ce_losses.CachedMultipleNegativesRankingLoss(
                model, mini_batch_size=mini_batch_size
            )
        if loss_name == "mnrl":
            return ce_losses.MultipleNegativesRankingLoss(model)
        if loss_name == "mse":
            return ce_losses.MSELoss(model)
        if loss_name == "margin_mse":
            return ce_losses.MarginMSELoss(model)
        if loss_name == "lambda":
            return ce_losses.LambdaLoss(model)
        if loss_name == "listnet":
            return ce_losses.ListNetLoss(model)
        raise ActuatorRefusal(f"Unsupported reranker loss {loss_name!r}.", code=CODES.refused)

    from sentence_transformers.sentence_transformer import losses as st_losses

    if loss_name == "mnrl":
        base_loss = st_losses.MultipleNegativesRankingLoss(model)
    elif loss_name == "cached_mnrl":
        base_loss = st_losses.CachedMultipleNegativesRankingLoss(
            model, mini_batch_size=mini_batch_size
        )
    elif loss_name == "cosent":
        base_loss = st_losses.CoSENTLoss(model)
    elif loss_name == "angle":
        base_loss = st_losses.AnglELoss(model)
    elif loss_name == "cosine":
        base_loss = st_losses.CosineSimilarityLoss(model)
    elif loss_name == "triplet":
        base_loss = st_losses.TripletLoss(model)
    elif loss_name == "gist":
        if not guide_model:
            raise ActuatorRefusal(
                "transform.embed.loss: gist requires transform.teacher_model as the guide model.",
                code=CODES.refused,
            )
        from sentence_transformers import SentenceTransformer

        guide_src, guide_rev, guide_local = _resolve_model_source(guide_model)
        g_kw = dict(guide_kwargs or {})
        g_kw.setdefault("local_files_only", guide_local)
        if guide_rev is not None:
            g_kw["revision"] = guide_rev
        guide = SentenceTransformer(guide_src, **g_kw)
        base_loss = st_losses.GISTEmbedLoss(model, guide=guide)
    else:
        raise ActuatorRefusal(f"Unsupported embedding loss {loss_name!r}.", code=CODES.refused)

    dims = sorted({int(d) for d in matryoshka_dims if int(d) > 0}, reverse=True)
    if dims:
        embed_dim = model.get_sentence_embedding_dimension()
        if isinstance(embed_dim, int) and embed_dim > 0:
            over = [d for d in dims if d > embed_dim]
            if over:
                raise ActuatorRefusal(
                    f"matryoshka_dims {over} exceed model embedding dimension ({embed_dim}). "
                    f"Use dimensions <= {embed_dim}. Nothing was trained.",
                    code=CODES.incompatible,
                )
            if embed_dim not in dims:
                dims = [embed_dim, *dims]
        return st_losses.MatryoshkaLoss(model, base_loss, matryoshka_dims=dims)
    return base_loss


def _attach_lora(model: Any, recipe: Any) -> None:
    """Attach a PEFT LoRA adapter natively to a ``SentenceTransformer`` or ``CrossEncoder``."""
    from peft import LoraConfig, TaskType

    lora = recipe.lora
    if lora is None:
        return
    targets = lora.targets
    if targets == "all-linear":
        target_modules: str | list[str] = "all-linear"
    elif isinstance(targets, (list, tuple)):
        target_modules = list(targets)
    else:
        target_modules = str(targets)
    task_type = (
        TaskType.SEQ_CLS if recipe.transform.kind == "rerank" else TaskType.FEATURE_EXTRACTION
    )
    peft_kwargs: dict[str, Any] = {
        "task_type": task_type,
        "r": int(lora.r),
        "lora_alpha": int(lora.alpha),
        "lora_dropout": float(lora.dropout),
        "target_modules": target_modules,
    }
    if recipe.lora_args:
        peft_kwargs.update(dict(recipe.lora_args))
    config = LoraConfig(**peft_kwargs)
    model.add_adapter(config)


def _merge_matryoshka_summary(
    before_table: Sequence[Mapping[str, Any]],
    after_table: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_dim_before = {int(row["dim"]): dict(row) for row in before_table if "dim" in row}
    merged: list[dict[str, Any]] = []
    for after in after_table:
        dim = int(after["dim"])
        before = by_dim_before.get(dim, {})
        entry: dict[str, Any] = {"dim": dim}
        for key in (
            "mrr@10",
            "ndcg@10",
            "recall@1",
            "recall@5",
            "recall@10",
            "spearman",
            "pearson",
        ):
            if key in after:
                entry[f"{key}_before"] = before.get(key)
                entry[f"{key}_after"] = after.get(key)
                if before.get(key) is not None and after.get(key) is not None:
                    entry[f"{key}_delta"] = float(after[key]) - float(before[key])
        merged.append(entry)
    return merged


def run_embed_recipe(
    recipe: Any,
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]] | None,
    run_dir: Path,
    output_dir: Path,
    eval_mode: str = "fast",
    verbose: bool = False,
) -> EmbedRunResult:
    """Execute bi-encoder (``embed``) or cross-encoder (``rerank``) fine-tuning end-to-end."""
    refuse_unavailable_embed(recipe)

    import torch
    from sentence_transformers import (
        CrossEncoder,
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.cross_encoder import (
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.training_args import BatchSamplers
    from transformers import TrainerCallback

    started = time.perf_counter()
    kind = recipe.transform.kind
    embed_cfg = recipe.transform.embed
    requested_loss = embed_cfg.loss if embed_cfg is not None else "auto"
    matryoshka_dims = (
        tuple(embed_cfg.matryoshka_dims)
        if (embed_cfg is not None and embed_cfg.matryoshka_dims)
        else ()
    )
    mini_batch_size = (
        int(embed_cfg.mini_batch_size)
        if (embed_cfg is not None and embed_cfg.mini_batch_size)
        else 16
    )
    query_prefix = str(embed_cfg.query_prefix or "") if embed_cfg is not None else ""
    document_prefix = str(embed_cfg.document_prefix or "") if embed_cfg is not None else ""

    if not train_rows:
        raise ActuatorRefusal(
            (
                f"transform.kind: {kind} received 0 training rows. Provide a non-empty "
                "dataset. Nothing was trained."
            ),
            code=CODES.refused,
        )

    settings = recipe.trainer_settings
    device, use_bf16, use_fp16 = _select_device_and_dtype(recipe)
    model_source, revision, local_only = _resolve_model_source(recipe.model)
    raw_model_args = dict(recipe.model_args or {})
    trust_remote = bool(raw_model_args.pop("trust_remote_code", False))

    model_kwargs: dict[str, Any] = dict(raw_model_args)
    if recipe.quantization == "nf4":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        )
    elif use_bf16:
        model_kwargs["dtype"] = torch.bfloat16
    elif use_fp16:
        model_kwargs["dtype"] = torch.float16

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Load model cleanly via upstream SentenceTransformer / CrossEncoder
    load_common: dict[str, Any] = {
        "device": device,
        "trust_remote_code": trust_remote,
        "local_files_only": local_only,
    }
    if revision is not None:
        load_common["revision"] = revision
    if model_kwargs:
        load_common["model_kwargs"] = model_kwargs

    seq_len: int | None = None
    if embed_cfg is not None and embed_cfg.max_seq_length is not None:
        seq_len = int(embed_cfg.max_seq_length)
    elif getattr(settings, "max_length", None) is not None:
        seq_len = int(settings.max_length)

    if kind == "rerank":
        if seq_len is not None:
            load_common["max_length"] = seq_len
        model: Any = CrossEncoder(model_source, num_labels=1, **load_common)
    else:
        model = SentenceTransformer(model_source, **load_common)
        if seq_len is not None:
            model.max_seq_length = seq_len

    # Baseline held-out evaluation BEFORE attaching adapter / training
    baseline_heldout = None
    baseline_metrics: dict[str, Any] = {}
    if eval_mode != "none" and eval_rows:
        if kind == "rerank":
            baseline_heldout, baseline_metrics = score_cross_encoder_rows(model, eval_rows)
        else:
            baseline_heldout, baseline_metrics = score_embedding_rows(
                model,
                eval_rows,
                matryoshka_dims=matryoshka_dims,
                query_prefix=query_prefix,
                document_prefix=document_prefix,
            )

    # Attach optional LoRA adapter
    if recipe.lora is not None:
        _attach_lora(model, recipe)

    # Build dataset and loss
    train_ds, data_mode = _build_embed_dataset(
        train_rows,
        kind=kind,
        loss_name=_resolve_loss_name(
            kind, requested_loss, "scored" if _is_scored_rows(train_rows) else "pair"
        ),
        query_prefix=query_prefix,
        document_prefix=document_prefix,
    )
    loss_name = _resolve_loss_name(kind, requested_loss, data_mode)
    loss_fn = _build_embed_loss(
        model,
        kind=kind,
        loss_name=loss_name,
        mini_batch_size=mini_batch_size,
        matryoshka_dims=matryoshka_dims,
        guide_model=recipe.transform.teacher_model,
        guide_kwargs={
            "device": device,
            "trust_remote_code": trust_remote,
            "local_files_only": local_only,
        },
    )

    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    save_steps = int(settings.save_steps) if settings.save_steps is not None else 0
    save_strategy = "steps" if save_steps > 0 else "no"
    save_total_limit = int(settings.save_total_limit or 2)

    lr = (
        float(settings.learning_rate)
        if settings.learning_rate is not None
        else (1e-4 if recipe.lora is not None else 2e-5)
    )
    batch_size = int(settings.per_device_train_batch_size or 16)
    grad_accum = int(settings.gradient_accumulation_steps or 1)
    warmup_ratio = float(settings.warmup_ratio if settings.warmup_ratio is not None else 0.1)
    weight_decay = float(settings.weight_decay if settings.weight_decay is not None else 0.01)

    common_args: dict[str, Any] = {
        "output_dir": str(checkpoints_dir),
        "learning_rate": lr,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "warmup_steps": warmup_ratio,
        "weight_decay": weight_decay,
        "lr_scheduler_type": str(settings.lr_scheduler_type or "cosine"),
        "bf16": use_bf16,
        "fp16": use_fp16,
        "seed": int(recipe.run.seed),
        "logging_steps": 1 if verbose else 10,
        "save_strategy": save_strategy,
        "save_total_limit": save_total_limit,
        "report_to": "none",
        "dataloader_num_workers": 0,
    }
    if save_steps > 0:
        common_args["save_steps"] = save_steps
    if recipe.budget.steps is not None:
        common_args["max_steps"] = int(recipe.budget.steps)
        common_args["num_train_epochs"] = 1
    else:
        common_args["num_train_epochs"] = int(recipe.budget.epochs or 1)
    if settings.optim:
        common_args["optim"] = str(settings.optim)
    if loss_name in ("mnrl", "cached_mnrl", "cmnrl", "gist"):
        # NO_DUPLICATES yields zero batches if unique queries < batch_size; guard cleanly.
        q_col = (
            "anchor"
            if "anchor" in train_ds.column_names
            else ("query" if "query" in train_ds.column_names else None)
        )
        n_unique_q = len(set(train_ds[q_col])) if q_col is not None else len(train_ds)
        if n_unique_q >= batch_size:
            common_args["batch_sampler"] = BatchSamplers.NO_DUPLICATES
    if recipe.trainer_args:
        common_args.update(dict(recipe.trainer_args))

    # Stop-and-Keep callback: honours `<run>/stop` sentinel (actuator stop), SIGTERM, and SIGUSR1
    stop_requested = {"flag": False}
    stop_file = run_dir / "stop"

    class _StopCallback(TrainerCallback):
        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if stop_requested["flag"] or stop_file.exists():
                stop_requested["flag"] = True
                control.should_training_stop = True
            return control

    prev_handlers: list[tuple[int, Any]] = []

    def _on_stop(_signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True

    for sig_name in ("SIGTERM", "SIGUSR1"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                prev_handlers.append((sig, signal.signal(sig, _on_stop)))
            except (ValueError, OSError):
                pass

    if kind == "rerank":
        t_args = CrossEncoderTrainingArguments(**common_args)
        trainer: Any = CrossEncoderTrainer(
            model=model,
            args=t_args,
            train_dataset=train_ds,
            loss=loss_fn,
            callbacks=[_StopCallback()],
        )
    else:
        t_args = SentenceTransformerTrainingArguments(**common_args)
        trainer = SentenceTransformerTrainer(
            model=model,
            args=t_args,
            train_dataset=train_ds,
            loss=loss_fn,
            callbacks=[_StopCallback()],
        )

    # Auto-resume from checkpoint if requested
    resume_ckpt = getattr(settings, "resume_from_checkpoint", None)
    try:
        train_out = trainer.train(resume_from_checkpoint=resume_ckpt)
    finally:
        for sig, prev in prev_handlers:
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass

    # Evaluate trained model on exact same held-out split
    trained_heldout = None
    trained_metrics: dict[str, Any] = {}
    if eval_mode != "none" and eval_rows:
        if kind == "rerank":
            trained_heldout, trained_metrics = score_cross_encoder_rows(model, eval_rows)
        else:
            trained_heldout, trained_metrics = score_embedding_rows(
                model,
                eval_rows,
                matryoshka_dims=matryoshka_dims,
                query_prefix=query_prefix,
                document_prefix=document_prefix,
            )

    # Save artifact cleanly (merge inner PEFT backbone when export_mode == "merged")
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_kind = (
        "peft_adapter"
        if (recipe.lora is not None and recipe.export_mode == "adapter")
        else "hf_model"
    )
    if recipe.lora is not None and recipe.export_mode == "adapter":
        model.save_pretrained(str(output_dir))
    else:
        if recipe.lora is not None:
            if (
                kind == "rerank"
                and hasattr(model, "model")
                and hasattr(model.model, "merge_and_unload")
            ):
                merged = model.model.merge_and_unload()
                if hasattr(merged, "_hf_peft_config_loaded"):
                    merged._hf_peft_config_loaded = False
                model.model = merged
            elif (
                kind == "embed"
                and len(model) > 0
                and hasattr(model[0], "auto_model")
                and hasattr(model[0].auto_model, "merge_and_unload")
            ):
                merged = model[0].auto_model.merge_and_unload()
                if hasattr(merged, "_hf_peft_config_loaded"):
                    merged._hf_peft_config_loaded = False
                model[0].auto_model = merged
            elif hasattr(model, "merge_and_unload"):
                model = model.merge_and_unload()
            else:
                raise ActuatorRefusal(
                    f"Cannot merge LoRA weights into {type(model).__name__} for export_mode='merged'. "
                    "Use --export adapter instead.",
                    code=CODES.refused,
                )
        model.save_pretrained(str(output_dir))

    peak_vram_gib: float | None = None
    if torch.cuda.is_available():
        peak_bytes = torch.cuda.max_memory_allocated()
        if peak_bytes > 0:
            peak_vram_gib = round(peak_bytes / (1024**3), 4)

    elapsed = time.perf_counter() - started
    raw_loss = getattr(train_out, "training_loss", None)
    train_loss = (
        float(raw_loss)
        if isinstance(raw_loss, (int, float)) and math.isfinite(float(raw_loss))
        else None
    )
    steps_completed = int(getattr(trainer.state, "global_step", 0))
    planned_steps = int(getattr(trainer.state, "max_steps", steps_completed) or steps_completed)
    epochs_completed = float(getattr(trainer.state, "epoch", 0.0) or 0.0)

    matryoshka_summary = _merge_matryoshka_summary(
        baseline_metrics.get("matryoshka", []),
        trained_metrics.get("matryoshka", []),
    )

    return EmbedRunResult(
        kind=kind,
        output_dir=output_dir,
        artifact_kind=artifact_kind,
        loss_name=loss_name,
        steps_completed=steps_completed,
        epochs_completed=epochs_completed,
        train_loss=train_loss,
        peak_vram_gib=peak_vram_gib,
        elapsed_seconds=round(elapsed, 3),
        stopped_early=bool(stop_requested["flag"]),
        matryoshka_dims=matryoshka_dims,
        baseline_heldout=baseline_heldout,
        trained_heldout=trained_heldout,
        baseline_metrics=baseline_metrics,
        trained_metrics=trained_metrics,
        matryoshka_summary=matryoshka_summary,
        training_summary={
            "method": kind,
            "loss": loss_name,
            "steps": steps_completed,
            "max_steps": planned_steps,
            "steps_completed": steps_completed,
            "epochs_completed": round(epochs_completed, 4),
            "train_loss": train_loss,
            "peak_vram_gib": peak_vram_gib,
            "elapsed_seconds": round(elapsed, 3),
            "train_runtime_s": round(elapsed, 3),
            "device": device,
            "dtype": "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32"),
            "matryoshka_dims": list(matryoshka_dims),
        },
    )

"""Embedding (bi-encoder) and reranker (cross-encoder) fine-tuning on sentence-transformers' own
trainers and evaluators, with a before/after score per held-out example (zero-torch import)."""

from __future__ import annotations

import contextlib
import importlib.util
import math
import random
import signal
import threading
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, addon_missing
from actuator.eval.heldout import HeldoutScore
from actuator.eval.stats import auroc
from actuator.runtime._process import handled

_LOSSES: dict[str, dict[str, tuple[str, tuple[str, ...]]]] = {
    "embed": {
        "mnrl": ("MultipleNegativesRankingLoss", ("pairs",)),
        "cached_mnrl": ("CachedMultipleNegativesRankingLoss", ("pairs",)),
        "cosent": ("CoSENTLoss", ("scored",)),
        "angle": ("AnglELoss", ("scored",)),
        "cosine": ("CosineSimilarityLoss", ("scored",)),
        "triplet": ("TripletLoss", ("pairs",)),
        "gist": ("GISTEmbedLoss", ("pairs",)),
    },
    "rerank": {
        "bce": ("BinaryCrossEntropyLoss", ("scored", "pairs")),
        "cmnrl": ("CachedMultipleNegativesRankingLoss", ("pairs",)),
        "mnrl": ("MultipleNegativesRankingLoss", ("pairs",)),
        "mse": ("MSELoss", ("scored", "pairs")),
        "margin_mse": ("MarginMSELoss", ()),
        "lambda": ("LambdaLoss", ()),
        "listnet": ("ListNetLoss", ()),
    },
}
_AUTO_LOSS = {
    ("embed", "scored"): "cosent",
    ("embed", "pairs"): "cached_mnrl",
    ("rerank", "scored"): "bce",
    ("rerank", "pairs"): "cmnrl",
}
_IN_BATCH_NEGATIVES = ("mnrl", "cached_mnrl", "cmnrl", "gist")
_COLUMNS = {"embed": ("sentence1", "sentence2", "score"), "rerank": ("query", "document", "label")}
_IR_METRICS = ("mrr@10", "ndcg@10", "recall@1", "recall@5", "recall@10")


@dataclass(frozen=True)
class EmbedRunResult:
    """What :func:`run_embed_recipe` made and how it measured."""

    kind: str
    output_dir: Path
    artifact_kind: str
    loss_name: str
    steps_completed: int
    epochs_completed: float
    train_loss: float | None
    peak_vram_gib: float | None
    elapsed_seconds: float
    stopped_early: bool = False
    matryoshka_dims: tuple[int, ...] = ()
    baseline_heldout: Any = None
    trained_heldout: Any = None
    baseline_metrics: dict[str, Any] = field(default_factory=dict)
    trained_metrics: dict[str, Any] = field(default_factory=dict)
    matryoshka_summary: list[dict[str, Any]] = field(default_factory=list)
    training_summary: dict[str, Any] = field(default_factory=dict)


def refuse_unavailable_embed(recipe: Any) -> None:
    """Refuse before any work when a package the run needs is missing."""
    needed = ["torch", "sentence-transformers", "datasets", "accelerate"]
    if recipe.lora is not None:
        needed.append("peft")
    missing = [p for p in needed if importlib.util.find_spec(p.replace("-", "_")) is None]
    if missing:
        kind = recipe.transform.kind
        raise addon_missing(
            f"transform.kind: {kind} requires [embed] (missing: {', '.join(missing)}). "
            "Install `pip install 'actuator-train[embed]'`. Nothing was run.",
            "embed",
            missing=missing,
            kind=kind,
        )


def _text(row: Mapping[str, Any], *keys: str) -> str:
    return next((str(row[k]).strip() for k in keys if row.get(k)), "")


def _rows_mode(rows: Sequence[Mapping[str, Any]]) -> str:
    scored = any(("label" in r or "score" in r) and "positive" not in r for r in rows)
    return "scored" if scored else "pairs"


def _scored_row(row: Mapping[str, Any]) -> tuple[str, str, float]:
    score = row.get("score") if row.get("label") is None else row["label"]
    if score is None:
        raise ValueError("scored pair row missing 'label' or 'score'")
    q = _text(row, "query", "sentence1", "text_a", "anchor")
    d = _text(row, "document", "passage", "sentence2", "text_b", "positive")
    return q, d, float(score)


def _retrieval_rows(rows: Sequence[Mapping[str, Any]]) -> Iterator[tuple[str, str, list[str]]]:
    for row in rows:
        query = _text(row, "query", "anchor", "question", "sentence1")
        positive = _text(row, "positive", "passage", "sentence2")
        if query and positive:
            listed = row.get("negatives")
            found = [row.get("negative"), *(listed if isinstance(listed, (list, tuple)) else ())]
            negs = (str(n).strip() for n in found if n is not None)
            yield query, positive, [n for n in negs if n]


def _finite(value: Any) -> float:
    number = float(value) if value is not None else 0.0
    return number if math.isfinite(number) else 0.0


def _score_embedder(
    model: Any, rows: Sequence[Mapping[str, Any]], cfg: Any
) -> tuple[HeldoutScore, dict[str, Any]]:
    """Evaluate a bi-encoder via ``InformationRetrievalEvaluator`` or
    ``EmbeddingSimilarityEvaluator`` across full and Matryoshka dimensions."""
    import numpy as np
    from sentence_transformers import util
    from sentence_transformers.evaluation import (
        EmbeddingSimilarityEvaluator,
        InformationRetrievalEvaluator,
    )

    width = model.get_sentence_embedding_dimension()
    width = int(width or len(model.encode(["x"], show_progress_bar=False)[0]))
    dims = sorted({d for d in cfg.matryoshka_dims or () if d < width})

    def across(fn: Any) -> tuple[dict[str, float], list[dict[str, Any]]]:
        scored = [(d, fn(None if d == width else d)) for d in (*dims, width)]
        return scored[-1][1], ([{"dim": d, **m} for d, m in scored] if dims else [])

    if _rows_mode(rows) == "scored":
        left, right, gold = map(list, zip(*map(_scored_row, rows), strict=True))
        s1 = [cfg.query_prefix + t for t in left]
        s2 = [cfg.document_prefix + t for t in right]
        enc = {"batch_size": 32, "normalize_embeddings": True, "show_progress_bar": False}
        a, b = (np.asarray(model.encode(s, **enc), dtype=np.float32) for s in (s1, s2))
        target = np.array(gold, dtype=np.float32) / max(1.0, max(map(abs, gold)))
        values = (1.0 - np.abs((a * b).sum(axis=1) - target)).tolist()
        varying = len(gold) >= 2 and len(set(gold)) >= 2
        sim_kw = {"similarity_fn_names": ["cosine"], "write_csv": False}

        def sim_at(td: int | None) -> dict[str, float]:
            ev = EmbeddingSimilarityEvaluator(s1, s2, gold, truncate_dim=td, **sim_kw)
            raw = ev(model) if varying else {}
            out = {k: _finite(raw.get(f"{k}_cosine")) for k in ("spearman", "pearson")}
            return {**out, "mean_alignment": sum(values) / len(values)} if td is None else out

        whole, sizes = across(sim_at)
        metric = "similarity"
        meta: dict[str, Any] = {"mode": "similarity", "n_pairs": len(rows)}
    else:
        positives: dict[str, set[str]] = defaultdict(set)
        docs: dict[str, str] = {}
        for query, positive, negatives in _retrieval_rows(rows):
            for doc in (positive, *negatives):
                docs.setdefault(doc, f"d{len(docs)}")
            positives[query].add(docs[positive])
        if not positives:
            return HeldoutScore("mrr@10", (None,) * len(rows)), {"n_queries": 0}
        doc_list = list(docs)
        queries = {f"q{i}": cfg.query_prefix + q for i, q in enumerate(positives)}
        corpus = {cid: cfg.document_prefix + d for d, cid in docs.items()}
        relevant = {f"q{i}": rel for i, rel in enumerate(positives.values())}

        class _IREval(InformationRetrievalEvaluator):
            def compute_metrics(self, queries_result_list: list[Any]) -> dict[str, Any]:
                self.mrrs = []
                self.top1 = []
                for qid, hits in zip(self.queries_ids, queries_result_list):
                    ranked = sorted(hits, key=lambda h: h["score"], reverse=True)
                    rel = self.relevant_docs[qid]
                    if ranked:
                        self.top1.append(ranked[0]["corpus_id"])
                    rr = (1.0 / (r + 1) for r, h in enumerate(ranked[:10]) if h["corpus_id"] in rel)
                    self.mrrs.append(next(rr, 0.0))
                return super().compute_metrics(queries_result_list)

        ir_kw = {"score_functions": {"cosine": util.cos_sim}, "write_csv": False}
        last: list[Any] = []

        def ir_at(td: int | None) -> dict[str, float]:
            ev = _IREval(queries, corpus, relevant, truncate_dim=td, **ir_kw)
            raw = ev(model)
            last[:] = [ev.mrrs, ev.top1]
            return {k: _finite(raw.get(f"cosine_{k}")) for k in _IR_METRICS}

        whole, sizes = across(ir_at)
        values = last[0]
        metric = "mrr@10"
        meta = {
            "mode": "retrieval",
            "n_queries": len(queries),
            "corpus_size": len(corpus),
            "top1_previews": [doc_list[int(cid[1:])] for cid in last[1][:8]],
        }
    return HeldoutScore(metric, tuple(values)), {
        **whole,
        **meta,
        "embedding_dim": width,
        "matryoshka": sizes,
    }


def _score_reranker(
    model: Any, rows: Sequence[Mapping[str, Any]]
) -> tuple[HeldoutScore, dict[str, Any]]:
    """Evaluate a cross-encoder via ``CrossEncoderRerankingEvaluator`` or
    ``CrossEncoderCorrelationEvaluator``."""
    import numpy as np
    from sentence_transformers.cross_encoder.evaluation import (
        CrossEncoderCorrelationEvaluator,
        CrossEncoderRerankingEvaluator,
    )

    groups: dict[str, list[tuple[str, float]]] = defaultdict(list)
    if _rows_mode(rows) == "scored":
        for query, doc, label in map(_scored_row, rows):
            if query and doc:
                groups[query].append((doc, label))
    else:
        pairs = list(_retrieval_rows(rows))
        positives: dict[str, set[str]] = defaultdict(set)
        for query, positive, _ in pairs:
            positives[query].add(positive)
        rng = random.Random(42)
        every = dict.fromkeys(positive for _, positive, _ in pairs)
        for query, positive, negatives in pairs:
            wrong = [n for n in negatives if n not in positives[query]]
            if not wrong:
                others = [d for d in every if d not in positives[query]]
                wrong = rng.sample(others, min(7, len(others)))
            groups[query] += [(positive, 1.0), *((n, 0.0) for n in wrong)]
    if not groups:
        return HeldoutScore("ndcg@10", (None,) * len(rows)), {"n_queries": 0}
    ranked = [(q, listed) for q, listed in groups.items() if len(listed) > 1]
    if len(ranked) >= max(1, len(groups) // 2):
        samples = []
        for q, listed in ranked:
            cut = 0.5 * max(1.0, max(v for _, v in listed))
            samples.append(
                {
                    "query": q,
                    "positive": [d for d, y in listed if y >= cut],
                    "negative": [d for d, y in listed if y < cut],
                }
            )
        ev_rows: list[tuple[float, float, int]] = []
        ev_scores: list[float] = []
        ev_labels: list[int] = []

        class _RerankEval(CrossEncoderRerankingEvaluator):
            def compute_metrics(
                self, is_relevant: list[int], pred_scores: Any, total_positives: int
            ) -> tuple[float, float, float]:
                mrr, ndcg, ap = super().compute_metrics(is_relevant, pred_scores, total_positives)
                top = int(np.asarray(pred_scores).argmax())
                ev_rows.append((float(ndcg), float(is_relevant[top]), top))
                ev_scores.extend(float(x) for x in pred_scores)
                ev_labels.extend(int(x) for x in is_relevant)
                return mrr, ndcg, ap

        raw = _RerankEval(samples, write_csv=False)(model)
        taken = iter(ev_rows)
        scored = [next(taken) if s["positive"] else (0.0, 0.0, -1) for s in samples]
        previews = [
            (s["positive"] + s["negative"])[r[2]] for r, s in zip(scored, samples) if r[2] >= 0
        ][:8]
        return HeldoutScore("ndcg@10", tuple(r[0] for r in scored)), {
            "mode": "rerank_grouped",
            "n_queries": len(ranked),
            "n_pairs": sum(len(listed) for _, listed in ranked),
            "ndcg@10": _finite(raw.get("ndcg@10")),
            "mrr@10": _finite(raw.get("mrr@10")),
            "recall@1": sum(hit for _, hit, _ in ev_rows) / len(ranked),
            "auroc": auroc(ev_scores, ev_labels),
            "top1_previews": previews,
        }

    pairs = [[q, doc] for q, listed in groups.items() for doc, _ in listed]
    labels = np.array([y for listed in groups.values() for _, y in listed], dtype=np.float64)
    scores = np.asarray(
        model.predict(pairs, batch_size=32, show_progress_bar=False), dtype=np.float64
    ).reshape(len(pairs), -1)[:, 0]
    logit = scores.min() < 0.0 or scores.max() > 1.0
    probs = 1.0 / (1.0 + np.exp(-scores.clip(-40.0, 40.0))) if logit else scores
    each = (1.0 - np.abs(probs - labels)).tolist()
    y_list = labels.tolist()
    corr = (
        CrossEncoderCorrelationEvaluator(pairs, y_list, write_csv=False)(model)
        if len(pairs) >= 2 and len(set(y_list)) >= 2
        else {}
    )
    return HeldoutScore("similarity", tuple(each)), {
        "mode": "rerank_pairs",
        "n_pairs": len(pairs),
        "accuracy": float(((probs >= 0.5) == (labels >= 0.5)).mean()),
        "auroc": auroc(scores.tolist(), [int(v > 0.5) for v in labels]),
        "spearman": _finite(corr.get("spearman")),
        "mean_score": sum(each) / len(each),
    }


def _training_set(
    kind: str, loss: str, mode: str, rows: Sequence[Mapping[str, Any]], cfg: Any
) -> Any:
    from datasets import Dataset

    first, second, target = _COLUMNS[kind]

    def pair(query: str, doc: str, label: float) -> dict[str, Any]:
        return {first: cfg.query_prefix + query, second: cfg.document_prefix + doc, target: label}

    if mode == "scored":
        return Dataset.from_list([pair(a, b, s) for a, b, s in map(_scored_row, rows) if a and b])
    parsed = list(_retrieval_rows(rows))
    if loss in ("bce", "mse"):
        made = []
        for i, (q, pos, negs) in enumerate(parsed):
            made.append(pair(q, pos, 1.0))
            wrongs = negs or ([parsed[(i + 1) % len(parsed)][1]] if len(parsed) > 1 else [])
            made.extend(pair(q, n, 0.0) for n in wrongs)
        return Dataset.from_list(made)
    shared = min((len(negs) for _, _, negs in parsed), default=0)
    if loss == "triplet" and not shared:
        raise ActuatorRefusal(
            "Embedding loss 'triplet' requires a 'negative' on every row.", code="refused"
        )
    named = ["negative"] if shared == 1 else [f"negative_{k + 1}" for k in range(shared)]
    asks = "query" if kind == "rerank" else "anchor"
    return Dataset.from_list(
        [
            {
                asks: cfg.query_prefix + q,
                "positive": cfg.document_prefix + pos,
                **{name: cfg.document_prefix + n for name, n in zip(named, negs)},
            }
            for q, pos, negs in parsed
        ]
    )


def _source(model: str) -> dict[str, Any]:
    from actuator.recipes.schema import hub_source

    name, revision = hub_source(model)
    path = Path(name).expanduser()
    resolved = str(path.resolve()) if path.exists() else name
    return {"model_name_or_path": resolved, "revision": revision}


def _build_loss(model: Any, recipe: Any, loss: str, cfg: Any, load: Mapping[str, Any]) -> Any:
    kind = recipe.transform.kind
    cached = {"mini_batch_size": cfg.mini_batch_size} if loss in ("cached_mnrl", "cmnrl") else {}
    if kind == "rerank":
        from sentence_transformers.cross_encoder import losses

        return getattr(losses, _LOSSES[kind][loss][0])(model, **cached)
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import losses

    if loss == "gist":
        teacher = recipe.transform.teacher_model
        if not teacher:
            raise ActuatorRefusal(
                "transform.embed.loss: gist requires transform.teacher_model.", code="refused"
            )
        uk = bool((recipe.model_args or {}).get("use_kernels", False))
        cached = {
            "guide": SentenceTransformer(
                **_source(teacher), **load, model_kwargs={"use_kernels": uk}
            )
        }
    base = getattr(losses, _LOSSES[kind][loss][0])(model, **cached)
    dims = sorted(set(cfg.matryoshka_dims or ()), reverse=True)
    if not dims:
        return base
    width = model.get_sentence_embedding_dimension() or dims[0]
    if dims[0] > width:
        raise ActuatorRefusal(
            f"matryoshka_dims {[d for d in dims if d > width]} exceed embedding dim ({width}).",
            code="incompatible",
        )
    return losses.MatryoshkaLoss(model, base, matryoshka_dims=list(dict.fromkeys([width, *dims])))


def _check_embed_finite(
    model: Any,
    *,
    final_loss: float | None = None,
    guard: Any = None,
    label: str = "weights",
    trainable_only: bool = True,
) -> None:
    """Refuse to export an embed/rerank model after non-finite loss or non-finite parameters."""
    from actuator.control.safety import non_finite_parameters

    msg = guard.failure_message() if guard is not None else None
    if msg is None and final_loss is not None and not math.isfinite(final_loss):
        msg = f"Training diverged (non-finite loss {final_loss!r}); stopped without exporting."
    if msg is None:
        bad = non_finite_parameters(model, trainable_only=trainable_only)
        if bad:
            msg = (
                f"Training diverged (non-finite {label} in {', '.join(bad)}); "
                "stopped without exporting."
            )
    if msg is not None:
        raise ActuatorRefusal(msg, code="non_finite_weights")


def _train(
    model: Any, recipe: Any, rows: Any, loss: Any, run_dir: Path, options: dict[str, Any]
) -> tuple[Any, float | None, bool]:
    import sentence_transformers as st
    from sentence_transformers import cross_encoder as ce
    from transformers import TrainerCallback

    from actuator.adapters.trl.progress import FiniteLossCallback

    s = recipe.trainer_settings
    extra = {
        k: getattr(s, k)
        for k in ("gradient_accumulation_steps", "optim")
        if getattr(s, k) is not None
    }
    args = {
        "output_dir": str(run_dir / "checkpoints"),
        "learning_rate": (1e-4 if recipe.lora else 2e-5)
        if s.learning_rate is None
        else s.learning_rate,
        "warmup_steps": 0.1 if s.warmup_ratio is None else s.warmup_ratio,
        "weight_decay": 0.01 if s.weight_decay is None else s.weight_decay,
        "lr_scheduler_type": s.lr_scheduler_type or "cosine",
        "seed": int(recipe.run.seed),
        "save_strategy": "steps" if s.save_steps else "no",
        "save_steps": s.save_steps or 500,
        "save_total_limit": 2 if s.save_total_limit is None else s.save_total_limit,
        "report_to": list(s.report_to) or "none",
        "num_train_epochs": 1 if recipe.budget.steps else int(recipe.budget.epochs or 1),
        "max_steps": recipe.budget.steps or -1,
        "logging_nan_inf_filter": False,
        **extra,
        **options,
        **(recipe.trainer_args or {}),
    }
    stop = threading.Event()

    class StopAsked(TrainerCallback):
        def on_step_end(self, _args: Any, _state: Any, control: Any, **_kw: Any) -> Any:
            if (run_dir / "stop").exists():
                stop.set()
            control.should_training_stop = control.should_training_stop or stop.is_set()
            return control

    finite_guard = FiniteLossCallback(None)
    rerank = recipe.transform.kind == "rerank"
    trainer_cls = ce.CrossEncoderTrainer if rerank else st.SentenceTransformerTrainer
    args_cls = (
        ce.CrossEncoderTrainingArguments if rerank else st.SentenceTransformerTrainingArguments
    )
    trainer = trainer_cls(
        model=model,
        args=args_cls(**args),
        train_dataset=rows,
        loss=loss,
        callbacks=[StopAsked(), finite_guard],
    )
    sigs = (
        handled(lambda *_: stop.set(), *(n for n in ("SIGTERM", "SIGUSR1") if hasattr(signal, n)))
        if threading.current_thread() is threading.main_thread()
        else contextlib.nullcontext()
    )
    with sigs:
        resume = getattr(s, "resume_from_checkpoint", None)
        final = trainer.train(resume_from_checkpoint=resume).training_loss
    _check_embed_finite(model, final_loss=final, guard=finite_guard)
    return trainer.state, final, stop.is_set()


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
    """Train an ``embed`` or ``rerank`` recipe, scoring the held-out rows before and after."""
    refuse_unavailable_embed(recipe)
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from sentence_transformers.training_args import BatchSamplers
    from transformers import set_seed

    started = time.perf_counter()
    kind = recipe.transform.kind
    if not train_rows:
        raise ActuatorRefusal(f"transform.kind: {kind} received 0 training rows.", code="refused")
    cfg = recipe.transform.embed
    mode = _rows_mode(train_rows)
    asked_loss = cfg.loss.strip().lower()
    loss_name = _AUTO_LOSS[kind, mode] if asked_loss == "auto" else asked_loss
    if loss_name not in _LOSSES[kind]:
        opts = ", ".join(("auto", *_LOSSES[kind]))
        raise ActuatorRefusal(
            f"Unknown {kind} loss {loss_name!r}. Supported: {opts}.", code="refused"
        )
    allowed_modes = _LOSSES[kind][loss_name][1]
    if not allowed_modes:
        supported = ", ".join(name for name, (_, modes) in _LOSSES[kind].items() if modes)
        raise ActuatorRefusal(
            f"{kind} loss {loss_name!r} requires pre-computed teacher margin scores or listwise "
            "document score arrays, which are not yet supported by the pairwise/scored dataset "
            f"loader. Use one of: auto, {supported}.",
            code="refused",
        )
    if mode not in allowed_modes:
        msg = (
            "requires scored (label/score) rows, not retrieval pairs"
            if mode == "pairs"
            else "requires retrieval pairs (query/positive), not scored rows"
        )
        raise ActuatorRefusal(f"{kind} loss {loss_name!r} {msg}.", code="refused")
    data = _training_set(kind, loss_name, mode, train_rows, cfg)
    s = recipe.trainer_settings
    found = torch.accelerator.current_accelerator(check_available=True)
    device = str(getattr(s, "device", None) or (found.type if found else "cpu"))
    cuda = device.startswith("cuda")
    asked = str(getattr(s, "dtype", None) or "").strip().lower()
    prec = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(asked, asked)
    precision = prec or (
        "bf16" if cuda and torch.cuda.is_bf16_supported() else "fp16" if cuda else "fp32"
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    set_seed(recipe.run.seed)
    mkw = dict(recipe.model_args or {})
    mkw.setdefault("use_kernels", False)
    load = {"device": device, "trust_remote_code": bool(mkw.pop("trust_remote_code", False))}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    if recipe.quantization == "nf4":
        from actuator.adapters.loading import nf4_config

        mkw["quantization_config"] = nf4_config(dtype)
    elif recipe.lora is None:
        # Full fine-tuning needs fp32 master weights so small updates do not round to zero in bf16
        # and fp16 GradScaler does not reject fp16 parameters; Trainer bf16/fp16 handles autocast.
        mkw["dtype"] = torch.float32
    elif precision != "fp32":
        mkw["dtype"] = dtype
    named = {**_source(recipe.model), **load, "model_kwargs": mkw}
    model = (
        CrossEncoder(**named, num_labels=1, max_length=s.max_length)
        if kind == "rerank"
        else SentenceTransformer(**named)
    )
    if kind != "rerank" and s.max_length:
        model.max_seq_length = int(s.max_length)

    def score() -> tuple[Any, dict[str, Any]]:
        if eval_mode == "none" or not eval_rows:
            return None, {}
        return (
            _score_reranker(model, eval_rows)
            if kind == "rerank"
            else _score_embedder(model, eval_rows, cfg)
        )

    before, before_metrics = score()
    if recipe.lora is not None:
        from peft import LoraConfig, TaskType

        lora = recipe.lora
        targets = lora.targets if isinstance(lora.targets, str) else list(lora.targets)
        task = TaskType.SEQ_CLS if kind == "rerank" else TaskType.FEATURE_EXTRACTION
        lkw = {
            "task_type": task,
            "r": lora.r,
            "lora_alpha": lora.alpha,
            "lora_dropout": lora.dropout,
            "target_modules": targets,
            **(recipe.lora_args or {}),
        }
        model.add_adapter(LoraConfig(**lkw))
    loss = _build_loss(model, recipe, loss_name, cfg, load)
    batch = int(s.per_device_train_batch_size or 16)
    options: dict[str, Any] = {
        "per_device_train_batch_size": batch,
        "bf16": precision == "bf16",
        "fp16": precision == "fp16",
        "logging_steps": 1 if verbose else 10,
    }
    if loss_name in _IN_BATCH_NEGATIVES and len(set(data[data.column_names[0]])) >= batch:
        options["batch_sampler"] = BatchSamplers.NO_DUPLICATES
    state, train_loss, stopped = _train(model, recipe, data, loss, run_dir, options)
    after, after_metrics = score()
    if after is not None and any(v is not None and not math.isfinite(v) for v in after.values):
        raise ActuatorRefusal(
            "Training diverged (non-finite held-out predictions); stopped without exporting.",
            code="non_finite_weights",
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    as_adapter = recipe.lora is not None and recipe.saved_as == "adapter"
    if recipe.lora is not None and not as_adapter:
        from peft.tuners.tuners_utils import BaseTunerLayer

        inner = model.transformers_model
        for name, layer in list(inner.named_modules()):
            if isinstance(layer, BaseTunerLayer):
                layer.merge()
                parent, _, leaf = name.rpartition(".")
                setattr(inner.get_submodule(parent), leaf, layer.get_base_layer())
        inner._hf_peft_config_loaded = False
        _check_embed_finite(model, label="merged weights", trainable_only=False)
    model.save_pretrained(str(output_dir))
    artifact = "peft_adapter" if as_adapter else "hf_model"
    vram = (
        round(torch.cuda.max_memory_allocated() / 1024**3, 4) if torch.cuda.is_available() else None
    )
    elapsed = round(time.perf_counter() - started, 3)
    epochs = float(state.epoch or 0.0)
    dims = tuple(cfg.matryoshka_dims or ())
    earlier = {r["dim"]: r for r in before_metrics.get("matryoshka", ())}
    matryoshka = []
    for row in after_metrics.get("matryoshka", ()):
        entry: dict[str, Any] = {"dim": row["dim"]}
        prev_row = earlier[row["dim"]]
        for k in row.keys() - {"dim", "mean_alignment"}:
            prev_val = prev_row[k]
            after_val = row[k]
            entry[f"{k}_before"] = prev_val
            entry[f"{k}_after"] = after_val
            entry[f"{k}_delta"] = after_val - prev_val
        matryoshka.append(entry)
    summary = {
        "method": kind,
        "loss": loss_name,
        "steps": state.global_step,
        "max_steps": state.max_steps,
        "steps_completed": state.global_step,
        "epochs_completed": round(epochs, 4),
        "train_loss": train_loss,
        "peak_vram_gib": vram or None,
        "elapsed_seconds": elapsed,
        "train_runtime_s": elapsed,
        "device": device,
        "dtype": precision,
        "matryoshka_dims": list(dims),
    }
    return EmbedRunResult(
        kind,
        output_dir,
        artifact,
        loss_name,
        state.global_step,
        epochs,
        train_loss,
        vram or None,
        elapsed,
        stopped,
        dims,
        before,
        after,
        before_metrics,
        after_metrics,
        matryoshka,
        summary,
    )

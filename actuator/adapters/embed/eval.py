"""Paired Before/After evaluation for embedding and reranker models.

Pure Python + stdlib statistics math (zero ``torch`` import at module load) so unit tests,
receipt narration, and offline inspection run cleanly anywhere. Model encoding imports
``numpy`` / ``torch`` lazily inside scoring entrypoints.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.eval.heldout import HeldoutScore

__all__ = [
    "compute_auroc",
    "compute_pearson",
    "compute_rerank_group_metrics",
    "compute_rerank_pair_metrics",
    "compute_retrieval_metrics",
    "compute_similarity_metrics",
    "compute_spearman",
    "score_cross_encoder_rows",
    "score_embedding_rows",
]


def _dcg_at_k(relevances: Sequence[float], k: int) -> float:
    total = 0.0
    for rank, rel in enumerate(relevances[:k], start=1):
        if rel > 0.0:
            total += (2.0**rel - 1.0) / math.log2(rank + 1.0)
    return total


def _ndcg_at_k(ranked_relevances: Sequence[float], k: int) -> float:
    ideal = _dcg_at_k(sorted(ranked_relevances, reverse=True), k)
    if ideal <= 0.0:
        return 0.0
    return _dcg_at_k(ranked_relevances, k) / ideal


def _rankdata(values: Sequence[float]) -> list[float]:
    """Average-tie ranks (1-indexed), stdlib only."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for idx in range(i, j + 1):
            ranks[order[idx]] = avg_rank
        i = j + 1
    return ranks


def compute_pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pearson correlation coefficient in ``[-1, 1]`` (``0.0`` on constant inputs)."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


def compute_spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rank correlation coefficient in ``[-1, 1]``."""
    if len(xs) < 2 or len(ys) != len(xs):
        return 0.0
    return compute_pearson(_rankdata(xs), _rankdata(ys))


def compute_auroc(scores: Sequence[float], labels: Sequence[float]) -> float | None:
    """Exact rank-based AUROC for binary labels (``> 0.5`` positive), or ``None`` if single-class."""
    if len(scores) != len(labels) or not scores:
        return None
    positives = [i for i, y in enumerate(labels) if y > 0.5]
    negatives = [i for i, y in enumerate(labels) if y <= 0.5]
    if not positives or not negatives:
        return None
    ranks = _rankdata(scores)
    pos_rank_sum = sum(ranks[i] for i in positives)
    n_pos = len(positives)
    n_neg = len(negatives)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_retrieval_metrics(
    similarity_matrix: Sequence[Sequence[float]],
    positive_indices: Sequence[Sequence[int]],
    *,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, Any]:
    """Compute per-query retrieval metrics over a ``[n_queries, n_corpus]`` similarity matrix.

    Returns aggregate means AND ``per_query`` MRR@10 / NDCG@10 / Recall@k vectors suitable for
    paired Wilcoxon + bootstrap Verdict comparison.
    """
    n_q = len(similarity_matrix)
    if n_q != len(positive_indices) or n_q == 0:
        raise ValueError("retrieval evaluation requires at least one query with aligned positives")
    mrr10_list: list[float] = []
    ndcg10_list: list[float] = []
    recalls: dict[int, list[float]] = {k: [] for k in ks}
    top1_indices: list[int] = []

    for q_idx, (sims, pos_list) in enumerate(zip(similarity_matrix, positive_indices)):
        pos_set = set(pos_list)
        if not pos_set:
            raise ValueError(f"query {q_idx} has no positive corpus document")
        # Deterministic tie-breaking by corpus index
        ranked = sorted(range(len(sims)), key=lambda d: (-float(sims[d]), d))
        top1_indices.append(ranked[0])

        # MRR@10
        rr = 0.0
        for rank, doc_idx in enumerate(ranked[:10], start=1):
            if doc_idx in pos_set:
                rr = 1.0 / rank
                break
        mrr10_list.append(rr)

        # NDCG@10 (binary relevance)
        rels = [1.0 if d in pos_set else 0.0 for d in ranked[: max(10, len(pos_set))]]
        ndcg10_list.append(_ndcg_at_k(rels, 10))

        # Recall@k
        for k in ks:
            hits = sum(1 for d in ranked[:k] if d in pos_set)
            recalls[k].append(hits / len(pos_set))

    summary: dict[str, Any] = {
        "n_queries": n_q,
        "mrr@10": sum(mrr10_list) / n_q,
        "ndcg@10": sum(ndcg10_list) / n_q,
        "per_query_mrr@10": mrr10_list,
        "per_query_ndcg@10": ndcg10_list,
        "top1_indices": top1_indices,
    }
    for k in ks:
        summary[f"recall@{k}"] = sum(recalls[k]) / n_q
        summary[f"per_query_recall@{k}"] = recalls[k]
    return summary


def compute_rerank_group_metrics(
    groups: Sequence[tuple[str, Sequence[float], Sequence[float]]],
) -> dict[str, Any]:
    """Compute per-query reranker metrics for grouped ``(query, scores, labels)`` triples."""
    if not groups:
        raise ValueError("reranker group evaluation requires at least one query group")
    ndcg10_list: list[float] = []
    mrr10_list: list[float] = []
    recall1_list: list[float] = []
    top1_indices: list[int] = []
    all_scores: list[float] = []
    all_labels: list[float] = []

    for _query, scores, labels in groups:
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
        ranked_labels = [float(labels[i]) for i in order]
        top1_indices.append(order[0])
        ndcg10_list.append(_ndcg_at_k(ranked_labels, 10))

        max_label = max(ranked_labels) if ranked_labels else 0.0
        pos_threshold = 0.5 if max_label <= 1.0 else max_label * 0.5
        rr = 0.0
        for rank, rel in enumerate(ranked_labels[:10], start=1):
            if rel >= pos_threshold and rel > 0.0:
                rr = 1.0 / rank
                break
        mrr10_list.append(rr)
        recall1_list.append(
            1.0
            if (ranked_labels and ranked_labels[0] >= pos_threshold and ranked_labels[0] > 0.0)
            else 0.0
        )
        all_scores.extend(float(s) for s in scores)
        all_labels.extend(float(y) for y in labels)

    n = len(groups)
    return {
        "n_queries": n,
        "ndcg@10": sum(ndcg10_list) / n,
        "mrr@10": sum(mrr10_list) / n,
        "recall@1": sum(recall1_list) / n,
        "auroc": compute_auroc(all_scores, all_labels),
        "per_query_ndcg@10": ndcg10_list,
        "per_query_mrr@10": mrr10_list,
        "per_query_recall@1": recall1_list,
        "top1_indices": top1_indices,
    }


def compute_rerank_pair_metrics(
    scores: Sequence[float],
    labels: Sequence[float],
) -> dict[str, Any]:
    """Compute per-pair binary classification / calibration metrics when queries are ungrouped."""
    if len(scores) != len(labels) or not scores:
        raise ValueError("reranker pair evaluation requires non-empty aligned scores and labels")
    raw_scores = [float(s) for s in scores]
    # Apply sigmoid uniformly across the whole batch whenever any score lies outside [0, 1]
    # (raw CrossEncoder logits) so monotonicity and threshold at 0.5 are never distorted.
    use_sigmoid = any(s < 0.0 or s > 1.0 for s in raw_scores)
    per_pair_alignment: list[float] = []
    correct = 0
    for s, y in zip(raw_scores, labels):
        prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, s)))) if use_sigmoid else s
        target = float(y)
        # Higher is better: 1 - |prob - target| in [0, 1]
        per_pair_alignment.append(1.0 - abs(prob - target))
        if (prob >= 0.5) == (target >= 0.5):
            correct += 1
    n = len(raw_scores)
    return {
        "n_pairs": n,
        "accuracy": correct / n,
        "auroc": compute_auroc(raw_scores, labels),
        "spearman": compute_spearman(raw_scores, labels),
        "per_pair_score": per_pair_alignment,
        "mean_score": sum(per_pair_alignment) / n,
    }


def compute_similarity_metrics(
    predicted: Sequence[float],
    gold: Sequence[float],
) -> dict[str, Any]:
    """Compute per-pair similarity alignment (higher is better) + Spearman / Pearson."""
    if len(predicted) != len(gold) or not predicted:
        raise ValueError(
            "similarity evaluation requires non-empty aligned predicted and gold scores"
        )
    gold_vals = [float(g) for g in gold]
    max_gold = max(abs(g) for g in gold_vals)
    scale = max_gold if max_gold > 1.0 else 1.0
    per_pair = [1.0 - abs(float(p) - (g / scale)) for p, g in zip(predicted, gold_vals)]
    return {
        "n_pairs": len(predicted),
        "spearman": compute_spearman(predicted, gold_vals),
        "pearson": compute_pearson(predicted, gold_vals),
        "mean_alignment": sum(per_pair) / len(per_pair),
        "per_pair_score": per_pair,
    }


def _extract_retrieval_fields(row: Mapping[str, Any]) -> tuple[str, str, list[str]]:
    """Extract ``(query, positive, negatives)`` from a normalized or raw retrieval row."""
    query = str(
        row.get("query") or row.get("anchor") or row.get("question") or row.get("sentence1") or ""
    ).strip()
    positive = str(row.get("positive") or row.get("passage") or row.get("sentence2") or "").strip()
    negatives: list[str] = []
    if row.get("negative") is not None and str(row["negative"]).strip():
        negatives.append(str(row["negative"]).strip())
    raw_negs = row.get("negatives")
    if isinstance(raw_negs, Sequence) and not isinstance(raw_negs, (str, bytes)):
        for item in raw_negs:
            text = str(item).strip()
            if text:
                negatives.append(text)
    return query, positive, negatives


def _extract_scored_fields(row: Mapping[str, Any]) -> tuple[str, str, float]:
    """Extract ``(text_a, text_b, score)`` from a scored-pairs row."""
    text_a = str(
        row.get("query") or row.get("sentence1") or row.get("text_a") or row.get("anchor") or ""
    ).strip()
    text_b = str(
        row.get("document")
        or row.get("passage")
        or row.get("sentence2")
        or row.get("text_b")
        or row.get("positive")
        or ""
    ).strip()
    raw_score = row.get("label") if row.get("label") is not None else row.get("score")
    if raw_score is None:
        raise ValueError("scored pair row missing 'label' or 'score'")
    return text_a, text_b, float(raw_score)


def _is_scored_rows(rows: Sequence[Mapping[str, Any]]) -> bool:
    if not rows:
        return False
    return any(
        isinstance(r, Mapping) and ("label" in r or "score" in r) and ("positive" not in r)
        for r in rows
    )


def score_embedding_rows(
    model: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    matryoshka_dims: Sequence[int] = (),
    query_prefix: str = "",
    document_prefix: str = "",
    batch_size: int = 32,
) -> tuple[HeldoutScore, dict[str, Any]]:
    """Score a ``SentenceTransformer`` model on held-out retrieval or scored-similarity rows.

    Returns ``(HeldoutScore, rich_metrics_dict)`` where ``HeldoutScore`` plugs directly into
    Actuator's paired Verdict & SHA-256 receipt pipeline.
    """
    import numpy as np

    if not rows:
        return HeldoutScore(metric="mrr@10", values=()), {"n_queries": 0}

    if _is_scored_rows(rows):
        texts_a: list[str] = []
        texts_b: list[str] = []
        gold: list[float] = []
        for row in rows:
            a, b, s = _extract_scored_fields(row)
            texts_a.append(query_prefix + a)
            texts_b.append(document_prefix + b)
            gold.append(s)
        emb_a = np.asarray(
            model.encode(
                texts_a, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
            ),
            dtype=np.float32,
        )
        emb_b = np.asarray(
            model.encode(
                texts_b, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
            ),
            dtype=np.float32,
        )
        sims = np.sum(emb_a * emb_b, axis=1).tolist()
        sim_metrics = compute_similarity_metrics(sims, gold)
        full_dim = int(emb_a.shape[1]) if emb_a.ndim == 2 else 0
        dim_table: list[dict[str, Any]] = []
        for dim in sorted({int(d) for d in matryoshka_dims if 0 < int(d) < full_dim}):
            sub_a = emb_a[:, :dim]
            sub_b = emb_b[:, :dim]
            sub_a = sub_a / np.maximum(np.linalg.norm(sub_a, axis=1, keepdims=True), 1e-12)
            sub_b = sub_b / np.maximum(np.linalg.norm(sub_b, axis=1, keepdims=True), 1e-12)
            sub_sims = np.sum(sub_a * sub_b, axis=1).tolist()
            sub_m = compute_similarity_metrics(sub_sims, gold)
            dim_table.append(
                {
                    "dim": dim,
                    "spearman": sub_m["spearman"],
                    "pearson": sub_m["pearson"],
                    "mean_alignment": sub_m["mean_alignment"],
                }
            )
        if dim_table:
            dim_table.append(
                {
                    "dim": full_dim,
                    "spearman": sim_metrics["spearman"],
                    "pearson": sim_metrics["pearson"],
                    "mean_alignment": sim_metrics["mean_alignment"],
                }
            )
        details = {
            "mode": "similarity",
            "n_pairs": sim_metrics["n_pairs"],
            "spearman": sim_metrics["spearman"],
            "pearson": sim_metrics["pearson"],
            "mean_alignment": sim_metrics["mean_alignment"],
            "embedding_dim": full_dim,
            "matryoshka": dim_table,
        }
        return (
            HeldoutScore(
                metric="similarity",
                values=tuple(float(v) for v in sim_metrics["per_pair_score"]),
            ),
            details,
        )

    # Retrieval evaluation: deduplicate corpus documents across all held-out positives + negatives
    # and group multiple positives for the same query.
    corpus_index: dict[str, int] = {}
    corpus_docs: list[str] = []

    def _add_doc(text: str) -> int:
        idx = corpus_index.get(text)
        if idx is None:
            idx = len(corpus_docs)
            corpus_index[text] = idx
            corpus_docs.append(text)
        return idx

    query_order: list[str] = []
    query_pos: dict[str, list[int]] = {}
    for row in rows:
        q, pos, negs = _extract_retrieval_fields(row)
        if not q or not pos:
            continue
        if q not in query_pos:
            query_order.append(q)
            query_pos[q] = []
        pos_idx = _add_doc(pos)
        if pos_idx not in query_pos[q]:
            query_pos[q].append(pos_idx)
        for neg in negs:
            _add_doc(neg)

    if not query_order or not corpus_docs:
        return HeldoutScore(metric="mrr@10", values=(None,) * len(rows)), {"n_queries": 0}

    q_texts = [query_prefix + q for q in query_order]
    c_texts = [document_prefix + d for d in corpus_docs]
    q_emb = np.asarray(
        model.encode(
            q_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        ),
        dtype=np.float32,
    )
    c_emb = np.asarray(
        model.encode(
            c_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        ),
        dtype=np.float32,
    )

    full_dim = int(q_emb.shape[1]) if q_emb.ndim == 2 else 0
    pos_indices = [query_pos[q] for q in query_order]

    def _eval_at_dim(dim: int | None) -> dict[str, Any]:
        if dim is None or dim >= full_dim:
            qe = q_emb
            ce = c_emb
        else:
            qe = q_emb[:, :dim]
            ce = c_emb[:, :dim]
            qe = qe / np.maximum(np.linalg.norm(qe, axis=1, keepdims=True), 1e-12)
            ce = ce / np.maximum(np.linalg.norm(ce, axis=1, keepdims=True), 1e-12)
        sims = (qe @ ce.T).tolist()
        return compute_retrieval_metrics(sims, pos_indices, ks=(1, 5, 10))

    full_m = _eval_at_dim(None)
    dim_table = []
    requested = sorted({int(d) for d in matryoshka_dims if 0 < int(d) < full_dim})
    for dim in requested:
        dm = _eval_at_dim(dim)
        dim_table.append(
            {
                "dim": dim,
                "mrr@10": dm["mrr@10"],
                "ndcg@10": dm["ndcg@10"],
                "recall@1": dm["recall@1"],
                "recall@5": dm["recall@5"],
                "recall@10": dm["recall@10"],
            }
        )
    if dim_table:
        dim_table.append(
            {
                "dim": full_dim,
                "mrr@10": full_m["mrr@10"],
                "ndcg@10": full_m["ndcg@10"],
                "recall@1": full_m["recall@1"],
                "recall@5": full_m["recall@5"],
                "recall@10": full_m["recall@10"],
            }
        )

    # Top-1 retrieved document previews stored in details (never in HeldoutScore.answers,
    # because ship_gate() runs generative text sanity checks whenever answers is non-empty).
    top1_previews = [
        corpus_docs[doc_idx] for doc_idx in full_m["top1_indices"][: min(8, len(query_order))]
    ]
    details = {
        "mode": "retrieval",
        "n_queries": full_m["n_queries"],
        "corpus_size": len(corpus_docs),
        "mrr@10": full_m["mrr@10"],
        "ndcg@10": full_m["ndcg@10"],
        "recall@1": full_m["recall@1"],
        "recall@5": full_m["recall@5"],
        "recall@10": full_m["recall@10"],
        "embedding_dim": full_dim,
        "matryoshka": dim_table,
        "top1_previews": top1_previews,
    }
    return (
        HeldoutScore(
            metric="mrr@10",
            values=tuple(float(v) for v in full_m["per_query_mrr@10"]),
        ),
        details,
    )


def score_cross_encoder_rows(
    model: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
) -> tuple[HeldoutScore, dict[str, Any]]:
    """Score a ``CrossEncoder`` model on held-out retrieval triplets or scored query-document rows."""
    if not rows:
        return HeldoutScore(metric="ndcg@10", values=()), {"n_queries": 0}

    # Build (query, doc, label) pairs.
    grouped: dict[str, list[tuple[str, float]]] = defaultdict(list)
    query_order: list[str] = []

    if _is_scored_rows(rows):
        for row in rows:
            q, doc, label = _extract_scored_fields(row)
            if not q or not doc:
                continue
            if q not in grouped:
                query_order.append(q)
            grouped[q].append((doc, label))
    else:
        # Retrieval pairs/triplets: score each query against its positive + explicit negatives
        # (or up to 7 deterministic distractors excluding ALL positives of that query).
        import random

        parsed = [_extract_retrieval_fields(r) for r in rows]
        positives_by_query: dict[str, set[str]] = defaultdict(set)
        all_pos_unique: list[str] = []
        seen_pos: set[str] = set()
        for q, pos, _ in parsed:
            if q and pos:
                positives_by_query[q].add(pos)
                if pos not in seen_pos:
                    seen_pos.add(pos)
                    all_pos_unique.append(pos)
        rng = random.Random(42)
        for q, pos, negs in parsed:
            if not q or not pos:
                continue
            if q not in grouped:
                query_order.append(q)
            grouped[q].append((pos, 1.0))
            q_positives = positives_by_query[q]
            cand_negs = [n for n in negs if n not in q_positives]
            if not cand_negs:
                pool = [d for d in all_pos_unique if d not in q_positives]
                cand_negs = rng.sample(pool, min(7, len(pool))) if pool else []
            for neg in cand_negs:
                grouped[q].append((neg, 0.0))

    if not query_order:
        return HeldoutScore(metric="ndcg@10", values=(None,) * len(rows)), {"n_queries": 0}

    # Flatten all pairs for a single batched model.predict() call
    flat_pairs: list[tuple[str, str]] = []
    slices: list[tuple[str, int, int, list[str], list[float]]] = []
    for q in query_order:
        docs_labels = grouped[q]
        start = len(flat_pairs)
        docs = [d for d, _ in docs_labels]
        labels = [y for _, y in docs_labels]
        for d in docs:
            flat_pairs.append((q, d))
        slices.append((q, start, len(flat_pairs), docs, labels))

    raw_preds = model.predict(flat_pairs, batch_size=batch_size, show_progress_bar=False)
    flat_scores = [float(x) if not hasattr(x, "__len__") else float(x[0]) for x in raw_preds]

    # Use grouped NDCG@10 whenever at least half of queries have >=2 candidate documents
    multi_doc = sum(1 for _, s, e, _, _ in slices if (e - s) >= 2)
    if multi_doc >= max(1, len(slices) // 2):
        group_inputs = [
            (q, flat_scores[s:e], labels) for q, s, e, _, labels in slices if (e - s) >= 2
        ]
        group_docs = [docs for _, s, e, docs, _ in slices if (e - s) >= 2]
        gm = compute_rerank_group_metrics(group_inputs)
        top1_previews = [
            group_docs[i][gm["top1_indices"][i]] for i in range(min(8, len(group_docs)))
        ]
        details = {
            "mode": "rerank_grouped",
            "n_queries": gm["n_queries"],
            "n_pairs": len(flat_pairs),
            "ndcg@10": gm["ndcg@10"],
            "mrr@10": gm["mrr@10"],
            "recall@1": gm["recall@1"],
            "auroc": gm["auroc"],
            "top1_previews": top1_previews,
        }
        return (
            HeldoutScore(
                metric="ndcg@10",
                values=tuple(float(v) for v in gm["per_query_ndcg@10"]),
            ),
            details,
        )

    all_labels = [y for _, _, _, _, ls in slices for y in ls]
    pm = compute_rerank_pair_metrics(flat_scores, all_labels)
    details = {
        "mode": "rerank_pairs",
        "n_pairs": pm["n_pairs"],
        "accuracy": pm["accuracy"],
        "auroc": pm["auroc"],
        "spearman": pm["spearman"],
        "mean_score": pm["mean_score"],
    }
    return (
        HeldoutScore(
            metric="similarity",
            values=tuple(float(v) for v in pm["per_pair_score"]),
        ),
        details,
    )

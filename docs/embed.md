# Embeddings & Rerankers (`--goal embed`, `--goal rerank`)

Fine-tune bi-encoder embedding models (for semantic search, RAG, and vector databases) and cross-encoder rerankers on your own domain data, with Actuator's automatic **query-grouped Before/After Verdict** (`MRR@10`, `NDCG@10`, `Recall@1/5/10`, and Matryoshka dimension trade-offs).

---

## 1. Install the Optional `[embed]` Extra

Base `actuator-train` stays zero-torch. Install the optional `sentence-transformers` integration when you want to train embeddings or rerankers:

```bash
pip install "actuator-train[embed]"
```

In Actuator Studio, open **This Computer → Add-ons** and click **Install** next to **Embeddings & Rerankers**.

---

## 2. Quick Start (1 Command)

### Bi-Encoder Embeddings (`--goal embed`)

```bash
# Built-in 60-query retrieval sample with Matryoshka truncation dimensions
actuator train example:tiny-embed \
  --goal embed \
  --model BAAI/bge-small-en-v1.5 \
  --matryoshka-dims 64,128,256 \
  --epochs 3 \
  --out runs/my-embedder
```

### Cross-Encoder Rerankers (`--goal rerank`)

```bash
# Built-in 20-query (60-pair) relevance sample with query-grouped NDCG@10 Verdict
actuator train example:tiny-rerank \
  --goal rerank \
  --model BAAI/bge-reranker-base \
  --epochs 3 \
  --out runs/my-reranker
```

Or run one of the 3 ready-to-run catalog recipes:

```bash
actuator recipes list --category embed
actuator run embed/bge-small-mnrl
actuator run embed/qwen3-embedding-matryoshka-lora
actuator run embed/bge-reranker-cross-encoder
```

---

## 3. Supported Data Formats (Auto-Detected)

Actuator auto-detects embedding and reranker JSONL, JSON, CSV, Parquet, or Hub datasets:

| Shape | Columns | Default Goal | Default Loss |
| --- | --- | --- | --- |
| **Retrieval pairs / triplets** | `query`, `positive` (or `anchor`, `positive`), optional `negative` / `negatives` | `embed` | `cached_mnrl` (GradCache MNRL with `NO_DUPLICATES` batching) |
| **Scored query-document pairs** | `query`, `document`, `label` (or `sentence1`, `sentence2`, `score`) | `rerank` | `bce` for `rerank`, `cosent` for `embed` |

---

## 4. Losses, Matryoshka Dimensions & LoRA

- **Bi-encoder losses (`--embed-loss`):** `auto`, `cached_mnrl` (GradCache for large effective negative pools in small VRAM), `mnrl`, `cosent`, `angle`, `cosine`, `triplet`, `gist` (with `--teacher <guide-model>`).
- **Reranker losses (`--embed-loss`):** `auto`, `bce`, `cmnrl`, `mnrl`, `mse`, `margin_mse`, `lambda`, `listnet`.
- **Matryoshka Representation Learning (`--matryoshka-dims 64,128,256,512`):** Wraps any bi-encoder loss so a single model produces high-recall embeddings at every target dimension, and automatically reports a paired before/after table across every dimension in the Verdict and `receipt.json`.
- **Full fine-tuning vs. LoRA:** Compact encoders (`<1B` parameters) default to full fine-tuning (`lr=2e-5`); pass `--lora-r 16` (or include a `lora:` block) to train a PEFT LoRA adapter (`lr=1e-4`), optionally paired with `--quant nf4` for multi-billion-parameter embedding models.
- **Query / Document prefixes:** Pass `--query-prefix "query: "` and `--document-prefix "passage: "` for prefix-conditioned models such as `intfloat/e5-base-v2` or BGE-instruct.

---

## 5. Honest Query-Grouped Paired Verdict

Before training starts, Actuator automatically holds back whole **query groups** (`group_by="query"`) so the same query never appears in both training and evaluation:

- **Bi-encoder retrieval (`embed`):** Scores the untouched original model and your trained model over the held-out query pool and corpus, measuring per-query **MRR@10**, **NDCG@10**, **Recall@1**, **Recall@5**, and **Recall@10** (plus every Matryoshka dimension when requested), tested with paired Wilcoxon signed-rank and paired bootstrap 95% confidence intervals.
- **Cross-encoder reranking (`rerank`):** Scores candidate documents per held-out query before and after training, measuring per-query **NDCG@10**, **MRR@10**, **Recall@1**, and **AUROC**, sealed into `receipt.json` with `--strict-gate` support.

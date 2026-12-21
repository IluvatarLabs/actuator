# Embeddings & Rerankers (`--goal embed`, `--goal rerank`)

Fine-tune bi-encoder embedding models (for semantic search, RAG, and vector databases) and cross-encoder rerankers on your own domain data. Each run evaluates before and after training on held-out query groups, reporting `MRR@10`, `NDCG@10`, `Recall@1/5/10`, and Matryoshka dimension trade-offs.

## 1. Install the Optional `[embed]` Extra

Base `actuator-train` does not install PyTorch. Install the `[embed]` extra to add `sentence-transformers` support:

```bash
pip install "actuator-train[embed]"
```

In Actuator Studio, open **This Computer -> Add-ons** and click **Install** next to **Embeddings & Rerankers**.

## 2. Quick Start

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

Or run a starter recipe from the catalog:

```bash
actuator recipes list --category embed
actuator run embed/bge-small-mnrl
actuator run embed/qwen3-embedding-matryoshka-lora
actuator run embed/bge-reranker-cross-encoder
```

## 3. Supported Data Formats

Actuator auto-detects JSONL, JSON, CSV, Parquet, and Hugging Face Hub datasets:

| Shape | Columns | Default Goal | Default Loss |
| --- | --- | --- | --- |
| **Retrieval pairs or triplets** | `query`, `positive` (or `anchor`, `positive`), optional `negative` / `negatives` | `embed` | `cached_mnrl` (GradCache MNRL with `NO_DUPLICATES` batching) |
| **Scored query-document pairs** | `query`, `document`, `label` (or `sentence1`, `sentence2`, `score`) | `rerank` | `bce` for `rerank`, `cosent` for `embed` |

## 4. Losses, Matryoshka Dimensions & LoRA

- **Bi-encoder losses (`--embed-loss`):** `auto`, `cached_mnrl` (GradCache for large effective negative pools in limited VRAM), `mnrl`, `cosent`, `angle`, `cosine`, `triplet`, and `gist` (with `--teacher <guide-model>`).
- **Reranker losses (`--embed-loss`):** `auto`, `bce`, `cmnrl`, `mnrl`, `mse`, `margin_mse`, `lambda`, and `listnet`.
- **Matryoshka Representation Learning (`--matryoshka-dims 64,128,256,512`):** Wraps any bi-encoder loss so a single model produces useful embeddings at every target dimension. The Verdict and `receipt.json` report before/after metrics at each dimension.
- **Full fine-tuning vs. LoRA:** Compact encoders (`<1B` parameters) default to full fine-tuning (`lr=2e-5`). Pass `--lora-r 16` (or include a `lora:` block) to train a PEFT LoRA adapter (`lr=1e-4`), optionally paired with `--quant nf4` for larger embedding models.
- **Query and document prefixes:** Pass `--query-prefix "query: "` and `--document-prefix "passage: "` for prefix-conditioned models such as `intfloat/e5-base-v2` or BGE-instruct.

## 5. Query-Grouped Verdict

Before training starts, Actuator holds back entire query groups (`group_by="query"`) so the same query never appears in both training and evaluation.

- **Bi-encoder retrieval (`embed`):** Scores the base model and trained model over the held-out query pool and corpus. Reports per-query **MRR@10**, **NDCG@10**, **Recall@1**, **Recall@5**, and **Recall@10** (plus each Matryoshka dimension), with paired Wilcoxon signed-rank tests and paired bootstrap 95% confidence intervals.
- **Cross-encoder reranking (`rerank`):** Scores candidate documents per held-out query before and after training. Reports per-query **NDCG@10**, **MRR@10**, **Recall@1**, and **AUROC**, saved to `receipt.json` with `--strict-gate` support.

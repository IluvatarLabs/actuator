# Vibe-Corpus, Trace Connectors & Decision / Router Specialists

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/00-actuator-studio-colab.ipynb)

---

## What You Will Build

Not every production problem needs a generative chat fine-tune. Two of the highest-ROI models in real engineering stacks are:

1. **Calibrated Decision Specialists (`kind: decision`):** Fast, frozen-backbone classifiers and scorers (`choice`, `noul` boolean, and ordinal `score` heads) for support ticket triage, prompt-injection defense, compliance tagging, or quality gates — calibrated with 121-point temperature scaling and packaged as SHA-256-verified local bundles (`actuator.decision(...)`).
2. **Cost-Quality LLM Routers (`kind: router`):** A compact local router trained on your real traffic traces that sends easy prompts to a cheap small model and escalates hard prompts to a frontier model — solving the exact piecewise-linear Pareto frontier within your `max_quality_drop` budget (`actuator.router(...)`).

And with **`actuator corpus`**, you can build the training corpus for SFT, preference, decision, or router workflows either **from a plain-English topic description (`actuator corpus vibe`)** or **directly from live production traces (`actuator corpus pull`)** — with SSRF-pinned HTTPS transport, automatic PII/secret redaction, encrypted reasoning-block stripping, and SHA-256 `corpus.json` manifests.

---

## Datasets, Connectors & Catalog Recipes

| Component | Source / Recipe | License | Role |
| --- | --- | --- | --- |
| **Trace Connectors (`actuator corpus pull`)** | `sitrep`, `langfuse`, `langsmith`, `braintrust`, `posthog`, or local `.jsonl`/`.ndjson` | Apache-2.0 (connectors) | Pulls real production traces into canonical `sft`, `decision`, `router`, or `tasks` shapes |
| **Vibe-Corpus (`actuator corpus vibe`)** | Plain-English topic + optional seed `--example` rows | Yours | Drafts a validated `ConceptDataSpec` YAML and zero-token plan before spending any generation tokens |
| **Decision Starter Recipes** | `sft/support-ticket-triage-decision`, `safety/prompt-injection-decision` | Apache-2.0 | Multi-question (`choice` + `noul` + `score`) or security classifiers on any HF causal LM |
| **Router Starter Recipe** | `sft/cost-quality-model-router` | Apache-2.0 | Cost-quality multi-model router with counterfactual Ship-Gate certification |

---

## Path A: Pull & Inspect a Production Trace Corpus (`actuator corpus pull`)

Pull real traces from SITREP, Langfuse, LangSmith, Braintrust, PostHog, or local JSONL logs. Credentials are read strictly from environment variables (e.g., `SITREP_TOKEN`, `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`, `LANGSMITH_API_KEY`, `BRAINTRUST_API_KEY`, `POSTHOG_PERSONAL_API_KEY`) or a `0600` `ACTUATOR_CREDENTIAL_FILE` — never written to job logs or CLI history:

```bash
# Pull traces for a support ticket decision model (PII redaction + reasoning-blob stripping ON by default)
actuator corpus pull sitrep \
  --host http://127.0.0.1:7487 \
  --project support-bot \
  --shape decision \
  --limit 1000 \
  --out corpora/support-decisions

# Or pull multi-model latency/quality traces for a cost-quality router
actuator corpus pull langfuse \
  --project prod-assistant \
  --shape router \
  --has-feedback \
  --limit 2000 \
  --out corpora/router-traces

# Verify SHA-256 digests and preview zero-weight token counts before training
actuator corpus inspect corpora/support-decisions --preview 5
```

> **In Actuator Studio (`actuator ui`):** Click **Build Corpus** (or open the Corpus drawer from **Examples** / **Describe what you want**) to switch between **Topic / Vibe Chat**, **Production Traces**, and **Documents** visually — with credentials stored strictly in an ephemeral `0600` file that never touches `job.json` or browser logs.

---

## Path B: Draft a Corpus from Scratch (`actuator corpus vibe`)

When you do not have production logs yet, start from a plain-English goal and optional seed examples:

```bash
actuator corpus vibe \
  "Triage B2B SaaS support tickets into billing, technical, account_access, or general with an escalation flag" \
  --method sft \
  --rows 200 \
  --heldout 40 \
  --provider ollama:qwen3:8b \
  --mask-pii \
  --out corpora/triage-spec.yaml

# Preview and build the held-out-first corpus
actuator data preview corpora/triage-spec.yaml
actuator data build corpora/triage-spec.yaml --out corpora/triage-data
actuator corpus inspect corpora/triage-data --preview 5
```

---

## Step 2: Train a Calibrated Decision Specialist (`kind: decision`)

`kind: decision` caches frozen post-norm features from any Hugging Face causal LM (even a tiny `Qwen/Qwen3-0.6B`), trains lightweight per-question `ResidualHead` MLPs (automatically sweeping residual vs. cold initialization so the head never starts worse than zero-shot on `select_fold`), calibrates probabilities via 121-point temperature scaling, and evaluates paired NLL, AUROC, ECE, and F1 on the untouched `report_fold`:

```bash
# Fetch and inspect the starter recipe
actuator recipes fetch sft/support-ticket-triage-decision --out triage-decision.yaml

# Train and certify on your dataset
actuator run triage-decision.yaml \
  --data corpora/support-decisions/train.jsonl \
  --out runs/triage-decision

# Read the paired Verdict
actuator explain runs/triage-decision --plain
```

Use the SHA-256-verified bundle directly in Python (tampered weights raise `IntegrityError` automatically):

```python
import actuator

clf = actuator.decision("runs/triage-decision/bundle")
result = clf.decide("We were charged twice on invoice #4481 and need a refund today.")
print(result)
```

*Reference measurement on `Qwen/Qwen3-0.6B` (single GPU):* `15/16` held-out rows improved (`ΔNLL -1.230`), category accuracy rose `93.75% -> 100.0%`, and tampering `decision_head.safetensors` failed closed with `IntegrityError`.

---

## Step 3: Train a Cost-Quality Model Router (`kind: router`)

`kind: router` structurally truncates a frozen causal LM at an intermediate layer (`layer: auto`), trains a masked multi-label BCE head on per-`(prompt, model)` traces, calibrates per-candidate temperatures, and solves the exact piecewise-linear upper-envelope routing threshold within your `max_quality_drop` budget:

```bash
actuator recipes fetch sft/cost-quality-model-router --out model-router.yaml

actuator run model-router.yaml \
  --data corpora/router-traces/train.jsonl \
  --out runs/model-router

actuator explain runs/model-router --plain
```

Run the fail-open local router in Python (if the router encounters an unexpected error or low confidence, it falls back safely to your configured `fallback` model):

```python
import actuator

router = actuator.router("runs/model-router/bundle")
choice = router.select("Summarize this 3-sentence standup update into bullet points.")
print(choice.model, choice.probabilities)
```

*Reference measurement on `Qwen/Qwen3-0.6B` (layer 12 truncation):* **56.25% cost savings** at **0.000 quality drop** (`1.000` routed accuracy matching the `1.000` oracle, `62.5%` traffic offloaded to the small model, `ECE = 7.57e-13`). When fewer than 10 complete prompt groups exist in `report_fold`, Actuator's Ship-Gate honestly marks the Verdict `inconclusive` rather than overclaiming savings.

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and build a verified decision or router specialist from my traces:
1. Run `actuator doctor --json`.
2. Pull traces with `actuator corpus pull <source> --shape decision --out corpora/my-corpus --json` (or draft a vibe corpus with `actuator corpus vibe "<goal>" --out corpora/spec.yaml --json`) and verify SHA-256 integrity via `actuator corpus inspect corpora/my-corpus --preview 5 --json`.
3. Fetch `sft/support-ticket-triage-decision` (or `sft/cost-quality-model-router` / `safety/prompt-injection-decision`), validate with `actuator validate --json`, and run training.
4. Run `actuator explain <run_dir> --json` and report held-out ΔNLL, AUROC/ECE (or cost savings at max_quality_drop), and bundle SHA-256 verification status.
```

---

## What to Check in Your Verdict

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Corpus integrity & hygiene** | `corpus.json` (`actuator corpus inspect`) | SHA-256 digests verified, PII/secrets redacted, encrypted reasoning blobs stripped |
| **Decision calibration (`decision`)** | `actuator explain --plain` / `receipt.json` | Paired `ΔNLL < 0` on untouched `report_fold`, improved AUROC/F1, low ECE after temperature scaling |
| **Counterfactual savings (`router`)** | `actuator explain --plain` / `receipt.json` | Meaningful cost reduction inside `max_quality_drop` with 1,000-resample bootstrap CI and `>= 10` complete report groups |
| **Bundle integrity** | `bundle_manifest.json` | `actuator.decision(...)` / `actuator.router(...)` loads cleanly and refuses tampered safetensors |

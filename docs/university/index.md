# Actuator University

**Hands-on post-training guides, curated recipes, and honest Before/After Verdicts for your own hardware.**

Actuator University brings together practical, outcome-driven workflows across five tracks: everyday data curation and fine-tuning, scientific AI and life sciences, safety, values, and preference alignment, modular compression ("Shrink & Certify"), and reproducible Model Showcases. Every guide is built around Actuator's **composable Lego-block architecture**: choose the exact data step, training method, verification harness, and export format you need — or start from a ready-to-run catalog recipe — and prove on strictly unseen held-out examples that your model actually improved.

---

## Five Learning Tracks

| Track | Focus | Guides | Start Here |
| --- | --- | --- | --- |
| **[General Post-Training & Data Curation](general/index.md)** | Turn private documents, PDFs, production traces, agent logs, human edits, system prompts, and OpenAI JSONL exports into verified models — plus failure-mode reliability, on-policy distillation (`SDFT`/`SDPO`/`MOPD`), visual Lego pipelines, Tri-Axis RSI / `kernel-opt`, and local multi-agent swarms | 16 guides | [Your Documents to a Private Expert](general/g1-documents-to-private-expert.md) |
| **[Scientific AI & Life Sciences](life-sciences/index.md)** | Grounded lab protocol assistants, PubMed citation RL (`env:sci-provenance`), statistical code RL (`env:sci-code`), RDKit chemistry (`env:sci-chem`), biomedical calibration (`--eval epistemic`), pathology/lab imaging & schemes, assay variant ranking, and the 8-Point Scientific Rigor Checklist | 8 guides | [Lab Protocols & SOPs to a Private Assistant](life-sciences/l1-lab-protocols-assistant.md) |
| **[Safety, Values & Preference](safety-and-preference/index.md)** | Arete-style values alignment, fine-tune safety drift (`--preserve-safety`), surgical refusal control (`--mode overrefusal` / `--mode topic`), company policy alignment, RL reward-hacking prevention (GRAFT), and preference methods (`DPO`, `KTO`, `ORPO`, `SimPO`) | 8 guides | [Values & Arete Spotlight](safety-and-preference/s1-values-arete.md) |
| **[Shrink & Certify (Modular Compression)](compression/index.md)** | Dynamic GGUF tool-calling preservation, Apple Silicon MLX `mixed_4_6` DWQ & wired-memory diagnostics, REAP MoE pruning + EoRA recovery, Blackwell `NVFP4`/FP8, and 8–16 GB Packed-GGUF LoRA 3-tier streaming for 35B–244B models | 4 guides | [Shrink Without Breaking Tool Calling](compression/c1-dynamic-gguf-tool-calling.md) |
| **[Model Showcases](showcases/index.md)** | "How We Trained It — And You Can Too": end-to-end reproducible Actuator recipes, receipts, and Verdicts for Iluvatar Labs open-weight releases | Showcase hub | [Model Showcases Overview](showcases/index.md) |

---

## Built Around Composable Lego Blocks

Every tutorial in Actuator University follows the same transparent structure rather than hiding training behind opaque abstractions:

1. **Prepare & inspect data honestly.** Validate schemas and token masks (`actuator data validate --model`), scan for personal data and secrets, deduplicate near-copies, check document grounding coverage, and keep held-out evaluation splits strictly separated from training rows.
2. **Compose transformations cleanly.** Run a single stage (`actuator train`), fetch a starter YAML from the 104-recipe catalog across 12 categories (`actuator recipes fetch`), or chain stages into a linear `PipelineRecipe` (`stages:`) or multi-step DAG (`steps:`) checked up front by `actuator validate` before any weights download.
3. **Prove improvement on unseen examples.** Every guide ends in Actuator's **Before/After Verdict** (`actuator explain --plain` / `--json`) with paired statistics, `format-invariants`, optional `--canary` / `--canary science` / `--eval epistemic` / `--eval safety`, and clear separation between task performance and behavioral targets.
4. **Ship anywhere.** Export verified checkpoints to Dynamic GGUF / Ollama (`--gguf`), Apple Silicon MLX (`--mlx`), vLLM (`--vllm`), or merged Hugging Face weights (`--merged`).

---

## Bring Your Own Compute, Local Judge, CLI Subscription, or API Key

Whenever a workflow needs a teacher model to synthesize training rows or a judge to score open-ended rubrics and pairwise win rates, Actuator supports **all three backends as equals** — with zero vendor lock-in:

| Backend | Example `--teacher` / `--judge` Syntax | Best For |
| --- | --- | --- |
| **Local open-weight models** *(default, zero cloud egress)* | `vllm://http://localhost:8000/Qwen/Qwen3-32B`, `ollama://qwen3:32b`, `qwen3guard-4b`, `gpt-oss-safeguard-20b` | Confidential company or lab data, repeatable offline audits, zero per-token API fees |
| **Local CLI subscriptions** *(uses subscriptions you already pay for)* | `cli:claude`, `cli:codex`, `cli:agy`, `cli:gemini`, `cli:opencode` | High-precision teacher generation and rubric/pairwise judging without provisioning separate API keys; invoked headlessly in read-only mode with tools disabled |
| **Bring-your-own API keys** | `openai/gpt-4o-mini`, `anthropic/claude-sonnet-4`, or any OpenAI-compatible endpoint (`OPENAI_BASE_URL` / `OPENAI_API_KEY`) | High-throughput cloud synthesis or rubric scoring, with explicit provider confirmation and optional PII masking (`--mask-pii`) before prompts leave your machine |

---

## Vibe Post-Training: Coding Agents & Studio

You can follow every guide in three ways:

- **Direct CLI or YAML Recipe:** Copy the exact commands on each page, or launch a one-click Colab notebook.
- **Coding-Agent Workflow (`SKILL.md` + `--json`):** Every General and Life Sciences guide includes a ready-to-paste prompt for Claude Code, Codex, Cursor, or another coding agent. Load Actuator's root [SKILL.md](../../SKILL.md) so your agent drives `actuator doctor --json`, `actuator data validate`, `actuator train --dry-run --json`, `actuator validate --json`, and `actuator explain --json` deterministically — checking exit codes and refusal records before spending GPU time.
- **Actuator Studio (`actuator ui` / Desktop App):** Pick starter templates visually, inspect and edit rows, monitor live training and Verdicts, and test your trained model side-by-side against the untouched base model in Compare Chat.

---

## Curated Starter Datasets (`iluvatarlabs/`)

Ready-to-run, permissively licensed slices formatted for Actuator with disjoint `train` and `test` splits:

| Dataset | License | Splits (`train` / `test`) | Compatible Methods | Guides |
| --- | --- | --- | --- | --- |
| [`iluvatarlabs/actuator-medmcqa-sft`](https://huggingface.co/datasets/iluvatarlabs/actuator-medmcqa-sft) | Apache-2.0 | 4,000 / 400 (topic-disjoint) | `sft`, `distill`, `es` | [Calibrated Decision Model](general/g2-calibrated-decision-model.md) · [Biomedical Decision Model](life-sciences/l5-biomedical-decision-model.md) |
| [`iluvatarlabs/actuator-pubmedqa-sft`](https://huggingface.co/datasets/iluvatarlabs/actuator-pubmedqa-sft) | MIT | 2,400 / 200 (PMID-disjoint) | `sft`, `distill`, `es` | [Literature Q&A](life-sciences/l2-literature-qa-citations.md) |
| [`iluvatarlabs/actuator-helpsteer3-preference`](https://huggingface.co/datasets/iluvatarlabs/actuator-helpsteer3-preference) | CC-BY-4.0 | 2,999 / 300 (prompt-disjoint) | `dpo`, `orpo`, `simpo`, `reward` | [Preference Methods](safety-and-preference/p1-preference-methods.md) · [Train Your Own Judge](general/g7-train-your-own-judge.md) |
| [`iluvatarlabs/actuator-helpsteer3-kto`](https://huggingface.co/datasets/iluvatarlabs/actuator-helpsteer3-kto) | CC-BY-4.0 | 2,999 / 300 (prompt-disjoint) | `kto` | [Preference Methods](safety-and-preference/p1-preference-methods.md) · [Thumbs Up/Down KTO](safety-and-preference/p2-thumbs-up-kto.md) |

---

## License Hygiene & Paired Verdicts

- **Permissive defaults only:** Built-in starter datasets, evaluation packs, and local judges default strictly to verified permissive licenses (MIT, Apache-2.0, CC-BY-4.0, or ODC-BY). Where a guide references a third-party `CC-BY-SA-4.0` or unlicensed external dataset for optional replication, it is explicitly labeled **download it yourself** and never bundled or mirrored.
- **Paired Verdict on every run:** Every tutorial trains on your data and scores the original base model against your trained checkpoint on strictly unseen held-out examples (`actuator explain <run_dir> --plain` / `receipt.json`), so you judge real task, calibration, and safety gains on your own hardware before exporting.

---

## Quick Links

- **[General Post-Training & Data Curation Track](general/index.md)** — 16 practical guides from PDFs, traces, and failure-mode reliability to on-policy distillation, visual pipelines, Tri-Axis RSI, and local swarms
- **[Scientific AI & Life Sciences Track](life-sciences/index.md)** — 8 domain guides + 8-Point Scientific Rigor Checklist powered by `env:sci-*`, `--eval epistemic`, and assay variant ranking
- **[Safety, Values & Preference Track](safety-and-preference/index.md)** — 8 alignment, values, refusal control, and preference guides
- **[Shrink & Certify (Compression) Track](compression/index.md)** — 4 guides covering Dynamic GGUF, Apple Silicon MLX DWQ, MoE prune + EoRA recovery, and 8–16 GB Packed-GGUF LoRA streaming
- **[Model Showcases](showcases/index.md)** — reproducible open-weight release recipes & Verdicts
- **[104 Production YAML Recipes](../../recipes/catalog/README.md)** · **[Free Colab Notebooks](../../notebooks/README.md)** · **[Reference Hub](../usage.md)**

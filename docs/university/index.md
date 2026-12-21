# Actuator University

Hands-on post-training guides, runnable recipes, and held-out Before/After Verdicts on your own hardware.

Actuator University organizes practical workflows across five tracks: data curation and fine-tuning, scientific AI and life sciences, safety and preference alignment, modular compression, and reproducible Model Showcases. Pick the data step, training method, evaluation check, and export format you need, or start from a catalog recipe and verify improvement on unseen examples.

## Five Learning Tracks

| Track | Focus | Start Here |
| --- | --- | --- |
| **[General Post-Training & Data Curation](general/index.md)** | Turn documents, PDFs, production traces, agent logs, human edits, system prompts, and JSONL exports into verified models. Covers failure-mode reliability, on-policy distillation (`SDFT`/`SDPO`/`MOPD`), visual pipelines, and GPU/Metal `kernel-opt`. | [Your Documents to a Private Expert](general/g1-documents-to-private-expert.md) |
| **[Scientific AI & Life Sciences](life-sciences/index.md)** | Grounded lab protocol assistants, PubMed citation RL (`env:sci-provenance`), statistical code RL (`env:sci-code`), RDKit chemistry (`env:sci-chem`), biomedical calibration (`--eval epistemic`), pathology/lab imaging, assay variant ranking, and the 8-Point Scientific Rigor Checklist. | [Lab Protocols & SOPs to a Private Assistant](life-sciences/l1-lab-protocols-assistant.md) |
| **[Safety, Values & Preference](safety-and-preference/index.md)** | Values alignment, fine-tune safety drift (`--preserve-safety`), surgical refusal control (`--mode overrefusal` / `--mode topic`), company policy alignment, RL reward-hacking prevention (GRAFT), and preference methods (`DPO`, `KTO`, `ORPO`, `SimPO`). | [Values & Arete Spotlight](safety-and-preference/s1-values-arete.md) |
| **[Shrink & Certify (Modular Compression)](compression/index.md)** | Dynamic GGUF tool-calling preservation, Apple Silicon MLX `mixed_4_6` DWQ and wired-memory diagnostics, REAP MoE pruning with EoRA recovery, Blackwell `NVFP4`/FP8, and 8-16 GB Packed-GGUF LoRA 3-tier streaming for 35B-244B models. | [Shrink Without Breaking Tool Calling](compression/c1-dynamic-gguf-tool-calling.md) |
| **[Model Showcases](showcases/index.md)** | End-to-end reproducible Actuator recipes, receipts, and Verdicts for Iluvatar Labs open-weight releases. | [Model Showcases Overview](showcases/index.md) |

## How the Guides Work

Every tutorial follows the same four-stage structure:

1. **Prepare and inspect data.** Validate schemas and token masks (`actuator data validate --model`), scan for personal data and secrets, deduplicate near-copies, check document grounding coverage, and separate held-out evaluation splits from training rows.
2. **Compose transformations.** Run a single stage (`actuator train`), fetch a starter YAML from the recipe catalog (`actuator recipes fetch`), or chain stages into a linear `PipelineRecipe` (`stages:`) or multi-step DAG (`steps:`). Run `actuator validate` before any weights download.
3. **Verify improvement on unseen examples.** Every guide ends with Actuator's **Before/After Verdict** (`actuator explain --plain` / `--json`), using paired statistics, `format-invariants`, and optional `--canary`, `--canary science`, `--eval epistemic`, or `--eval safety`.
4. **Export to your runtime.** Ship verified checkpoints to Dynamic GGUF / Ollama (`--gguf`), Apple Silicon MLX (`--mlx`), vLLM (`--vllm`), or merged Hugging Face weights (`--merged`).

## Teacher & Judge Backends

When a workflow needs a teacher model to synthesize training rows or a judge to score open-ended rubrics and pairwise comparisons, Actuator supports three backend types:

| Backend | Example `--teacher` / `--judge` Syntax | Best For |
| --- | --- | --- |
| **Local open-weight models** *(default, zero cloud egress)* | `vllm://http://localhost:8000/Qwen/Qwen3-32B`, `ollama://qwen3:32b`, `qwen3guard-4b`, `gpt-oss-safeguard-20b` | Confidential company or lab data, repeatable offline audits, zero per-token API fees |
| **Local CLI subscriptions** | `cli:claude`, `cli:codex`, `cli:agy`, `cli:gemini`, `cli:opencode` | Teacher generation and rubric or pairwise judging without separate API keys; invoked headlessly in read-only mode with tools disabled |
| **API keys** | `openai/gpt-4o-mini`, `anthropic/claude-sonnet-4`, or any OpenAI-compatible endpoint (`OPENAI_BASE_URL` / `OPENAI_API_KEY`) | High-throughput cloud synthesis or rubric scoring, with explicit provider confirmation and optional PII masking (`--mask-pii`) |

## Coding Agents & Studio

Follow any guide in three ways:

- **CLI or YAML recipe:** Run the commands on each page or launch a Colab notebook.
- **Coding agents (`SKILL.md` + `--json`):** General and Life Sciences guides include copy-paste prompts for Claude Code, Codex, Cursor, or other coding agents. Load Actuator's root [SKILL.md](../../SKILL.md) so the agent drives `actuator doctor --json`, `actuator data validate`, `actuator train --dry-run --json`, `actuator validate --json`, and `actuator explain --json`, checking exit codes and refusal records before spending GPU time.
- **Actuator Studio (`actuator ui` / Desktop App):** Pick starter templates visually, inspect and edit rows, monitor live training and Verdicts, and test your trained model side-by-side against the base model in Compare Chat.

## Curated Starter Datasets (`iluvatarlabs/`)

Permissively licensed dataset slices formatted for Actuator with disjoint `train` and `test` splits:

| Dataset | License | Splits (`train` / `test`) | Compatible Methods | Guides |
| --- | --- | --- | --- | --- |
| [`iluvatarlabs/actuator-medmcqa-sft`](https://huggingface.co/datasets/iluvatarlabs/actuator-medmcqa-sft) | Apache-2.0 | 4,000 / 400 (topic-disjoint) | `sft`, `distill` | [Calibrated Decision Model](general/g2-calibrated-decision-model.md) · [Biomedical Decision Model](life-sciences/l5-biomedical-decision-model.md) |
| [`iluvatarlabs/actuator-pubmedqa-sft`](https://huggingface.co/datasets/iluvatarlabs/actuator-pubmedqa-sft) | MIT | 2,400 / 200 (PMID-disjoint) | `sft`, `distill` | [Literature Q&A](life-sciences/l2-literature-qa-citations.md) |
| [`iluvatarlabs/actuator-helpsteer3-preference`](https://huggingface.co/datasets/iluvatarlabs/actuator-helpsteer3-preference) | CC-BY-4.0 | 2,999 / 300 (prompt-disjoint) | `dpo`, `orpo`, `simpo`, `reward` | [Preference Methods](safety-and-preference/p1-preference-methods.md) · [Train Your Own Judge](general/g7-train-your-own-judge.md) |
| [`iluvatarlabs/actuator-helpsteer3-kto`](https://huggingface.co/datasets/iluvatarlabs/actuator-helpsteer3-kto) | CC-BY-4.0 | 2,999 / 300 (prompt-disjoint) | `kto` | [Preference Methods](safety-and-preference/p1-preference-methods.md) · [Thumbs Up/Down KTO](safety-and-preference/p2-thumbs-up-kto.md) |

## License Hygiene & Paired Verdicts

- **Permissive defaults:** Built-in starter datasets, evaluation packs, and local judges default to verified permissive licenses (MIT, Apache-2.0, CC-BY-4.0, or ODC-BY). Optional third-party `CC-BY-SA-4.0` or unlicensed external datasets are labeled **download it yourself** and never bundled or mirrored.
- **Paired Verdict on every run:** Every tutorial compares the original base model against your trained checkpoint on unseen held-out examples (`actuator explain <run_dir> --plain` / `receipt.json`) before you export.

## Quick Links

- **[General Post-Training & Data Curation](general/index.md):** PDFs, traces, failure-mode reliability, on-policy distillation, visual pipelines, and GPU/Metal kernel optimization.
- **[Scientific AI & Life Sciences](life-sciences/index.md):** Domain guides and the 8-Point Scientific Rigor Checklist using `env:sci-*`, `--eval epistemic`, and assay variant ranking.
- **[Safety, Values & Preference](safety-and-preference/index.md):** Values alignment, refusal control, and preference optimization.
- **[Shrink & Certify (Compression)](compression/index.md):** Dynamic GGUF, Apple Silicon MLX DWQ, MoE pruning with EoRA recovery, and 8-16 GB Packed-GGUF LoRA streaming.
- **[Model Showcases](showcases/index.md):** Reproducible open-weight release recipes and Verdicts.
- **[YAML Recipe Catalog](../../recipes/catalog/README.md)** · **[Colab Notebooks](../../notebooks/README.md)** · **[Reference Hub](../usage.md)**

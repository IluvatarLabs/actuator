# Actuator University: General Post-Training & Data Curation Track

*Actuator University · [Back to University Hub](../index.md)*

**Turn proprietary documents, structured PDFs, agent logs, human edits, and system prompts into compact, verified open-weight models — without guessing whether training helped.**

Most fine-tuning tutorials stop at "loss went down" on a toy public chat set. This track focuses on the real workflows teams actually run: turning messy internal files into checked datasets, eliminating PII leakage, calibrating model confidence, enforcing exact JSON schemas, compressing expensive agent traces, migrating away from hosted fine-tuning, and picking the right method and model size for the computer on your desk.

---

## Curriculum

| # | Guide | Outcome | Primary Data & License | Starter Recipe / Command |
| --- | --- | --- | --- | --- |
| 1 | **[Your Documents to a Private Expert](g1-documents-to-private-expert.md)** | Verified Q&A with grounding checks, near-dedup, PII scan, and document coverage report → QLoRA SFT → Ollama | Your PDFs, DOCX, Markdown, or text files (yours) | `notebooks/09-own-documents-to-model.ipynb` · `sft/qwen3-4b-qlora` |
| 2 | **[A Calibrated Decision Model](g2-calibrated-decision-model.md)** | Accurate classification & routing with honest confidence and abstention measured by `--eval epistemic` | Public or private decision prompts (`openlifescienceai/medmcqa` Apache-2.0 or your own CSV/JSONL) | `sft/qwen3.5-4b-qlora` |
| 3 | **[Exact JSON Extraction from PDFs & Tables](g3-exact-json-from-pdfs.md)** | Reliable schema-valid JSON extraction from ~300 invoice/form/table examples checked with `format-invariants` | Your PDFs/tables + ~300 labeled JSON extractions (yours) | `sft/qwen3-4b-qlora` · `env:json-schema` |
| 4 | **[Shrink Your Agent: Train on Passing Runs](g4-shrink-your-agent-traces.md)** | Import agent traces, keep passing runs, filter leakage, and train a fast compact specialist | Your agent execution logs via `actuator data traces` (yours) | `sft/qwen3-4b-qlora` · `compress/local-agent-8gb` |
| 5 | **[Write Like Us: House Style SFT Then DPO](g5-house-style-then-dpo.md)** | Teach brand voice via SFT, then align polish on `(human_edit, draft)` pairs judged by blind pairwise win rate | Your approved docs & human edits (yours) | `sft/qwen3-8b-lora` → `preference/dpo-qwen3-8b-qlora` |
| 6 | **[Turn a System Prompt Into the Model](g6-system-prompt-distillation.md)** | Bake a long system prompt into weights with `actuator data distill-prompt` and verify parity without the prompt | Your system prompt + representative user queries (yours) | `sft/qwen3-4b-qlora` |
| 7 | **[Train Your Own Judge](g7-train-your-own-judge.md)** | Train a local rubric or `kind: reward` scoring model and validate it on 25 hand-graded rows | `nvidia/HelpSteer3` (CC-BY-4.0) or your own scored pairs + 25 hand-graded rows | `kind: reward` · `actuator eval --calibrate-judge` |
| 8 | **[Bring Your OpenAI Fine-Tuning Data](g8-migrate-from-openai-finetuning.md)** | Drop existing OpenAI `messages` JSONL straight into local open-weight QLoRA with a paired Verdict | Your existing OpenAI fine-tuning `.jsonl` export (yours) | `sft/qwen3-8b-lora` · `sft/llama3.1-8b-qlora` |
| 9 | **[Which Method Fits My Data?](g9-which-method-fits-my-data.md)** | Practical decision matrix across SFT, DPO/SimPO/KTO/ORPO, GRPO/ES, Distillation, and Surgery | Reference guide (no dataset required) | `actuator data validate` · `actuator recipes list` |
| 10 | **[What My Computer Can Train](g10-what-my-computer-can-train.md)** | Hardware fit guide across 8 GB, 12 GB, 15 GB Colab, 24 GB, multi-GPU FSDP2, and Apple Silicon Mac | Reference guide (`example:tiny-sft`, Apache-2.0) | `actuator doctor --json` · catalog presets |
| 11 | **[Post-Training Failure Modes & GPU-Cluster Reliability](g11-failure-modes-and-cluster-reliability.md)** | Prevent silent token-mask bugs, split leakage, loss spikes, forgetting, reward hacking, and cluster drops | Reference guide + your own dataset | `actuator data validate`, `--plan`, `--preserve-kl`, `actuator resume` |
| 12 | **[Vibe-Corpus, Trace Connectors & Decision / Router Specialists](g12-vibe-corpus-and-specialist-routers.md)** | Pull traces from SITREP/Langfuse/LangSmith/Braintrust/PostHog or draft via Vibe-Corpus → train SHA-256 `decision` & `router` bundles | Your production traces or topic prompt (yours) | `actuator corpus pull|vibe`, `sft/support-ticket-triage-decision`, `sft/cost-quality-model-router` |
| 13 | **[On-Policy Distillation: SDFT, SDPO & Multi-Teacher MOPD](g13-on-policy-distillation.md)** | Eliminate exposure bias and preserve general skills via hint self-distillation, verifiable SDPO, multi-teacher Uni-MOPD/MOPD, and Context Cartridges | `trl-lib/tldr`, `env:math-verify`, `HuggingFaceH4/no_robots`, or your own rows | `distill/self-distill-1gpu`, `distill/sdpo-verifiable-math-1gpu`, `distill/uni-mopd-local-1gpu`, `distill/context-cartridge` |
| 14 | **[Composable Lego Pipelines in YAML and Actuator Studio](g14-visual-lego-pipelines.md)** | Chain training, safety, compression, and harness blocks with topological validation, Fix Order, SVG Attribution Charts, and verified `.zip` bundles | Any catalog `stages:` / `steps:` recipe or custom pipeline | Studio **Build a Pipeline** · `actuator validate` · `actuator explain` |
| 15 | **[Tri-Axis Self-Improvement: Weights, Harnesses & Custom Kernels](g15-triaxis-forge-and-kernel-opt.md)** | Mine Git/PR recoveries into gated Forge loops, verify Triton/MLX kernels under 5-stage roofline guards, and coordinate Tri-Axis co-optimization | Your Git/PR history or `env:kernel-bench` (Apache-2.0) | `actuator forge`, `actuator kernel-opt`, `actuator triaxis`, `actuator trainer-api` |
| 16 | **[Train a Local Multi-Agent Swarm](g16-train-a-local-swarm.md)** | Collect leaderless shared-board rollouts, filter with own-turn loss masking, eliminate silent-agent & anchoring collapse, and certify `Team@k` vs. Solo | `env:math-verify`, `env:python-exec`, `openai/gsm8k` (MIT), or your JSONL tasks | `actuator swarm train` · `harness/local-swarm-self-distill` |

---

## How to Run Any Guide in This Track

1. **Check your machine first:**
   ```bash
   actuator doctor --json
   ```
2. **Use the coding-agent prompt on each page** if you work inside Claude Code, Codex, Cursor, or another coding agent with Actuator's [SKILL.md](../../../SKILL.md) loaded — every preflight and Verdict command emits structured `--json`.
3. **Or run in Google Colab / Studio:** Use the Colab link at the top of each guide, or open `actuator ui` to drive the same workflow visually.
4. **Read the Verdict before exporting:** Every guide separates training loss from held-out paired evidence (`actuator explain <run_dir> --plain`).

---

## License Hygiene & Paired Verdicts

- **Permissive defaults only:** Every default public dataset referenced in this track carries a verified permissive license (MIT, Apache-2.0, CC-BY-4.0, or ODC-BY).
- **Paired Verdict on every run:** Every tutorial trains on your data and scores the original base model against your trained checkpoint on strictly unseen held-out examples (`actuator explain <run_dir> --plain`), giving you real paired metrics in `receipt.json` before exporting.

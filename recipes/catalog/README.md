# Actuator Production Recipe Catalog

Ready-to-run YAML recipes (89 total across 10 categories: 67 training, decision/router specialist, preference, RL/ES, embeddings/rerankers, safety, science & distillation + 11 compression/quantization + 11 agent-harness pipelines) across **33M to 70B+** models, single consumer GPUs (including 8–16 GB packed-GGUF 3-tier streaming), multi-GPU FSDP2 clusters, agent harness co-optimization pipelines, and Apple Silicon Macs — every file in this catalog runs directly with `actuator run`.

Every recipe uses validated defaults (`r=16, alpha=16, dropout=0.0, weight_decay=0.01`, effective batch 8 for SFT; safe `1e-5` learning rate for DPO/KTO/ORPO; `2048`-token completions for GRPO), rolling checkpoints enabled out of the box, and, wherever a recipe trains on a dataset, Actuator's **Before/After Verdict** on examples held back from it, on one GPU or several (`actuator run RECIPE --dry-run` says on how many).

## Browse & Fetch from the CLI

```bash
# List every recipe in the catalog
actuator recipes list

# Copy a recipe into your working directory so you can customize it
actuator recipes fetch sft/qwen3-4b-qlora --out my-recipe.yaml

# Preview what a recipe will do (and on how many held-back examples it will be judged), then run it
actuator run my-recipe.yaml --dry-run
actuator run my-recipe.yaml
```

Machine-readable metadata for every recipe lives in [index.json](index.json).

---

## Supervised Fine-Tuning (`sft/`)

| Recipe | Model | Precision / Adapter | Min VRAM | Hardware |
| --- | --- | --- | --- | --- |
| [qwen3-4b-qlora.yaml](sft/qwen3-4b-qlora.yaml) | `Qwen/Qwen3-4B` | 4-bit NF4 QLoRA | 8 GB | Consumer GPU / free Colab 15 GB GPU |
| [qwen3-8b-lora.yaml](sft/qwen3-8b-lora.yaml) | `Qwen/Qwen3-8B` | bf16 LoRA | 24 GB | RTX 3090 / RTX 4090 / 24 GB L4 |
| [qwen3-14b-qlora.yaml](sft/qwen3-14b-qlora.yaml) | `Qwen/Qwen3-14B` | 4-bit NF4 QLoRA | 16 GB | RTX 4080 / RTX 3090 / 24 GB L4 |
| [qwen3-32b-qlora.yaml](sft/qwen3-32b-qlora.yaml) | `Qwen/Qwen3-32B` | 4-bit NF4 QLoRA + offload | 24 GB | RTX 3090 / RTX 4090 / 48 GB GPU |
| [llama3.2-3b-qlora.yaml](sft/llama3.2-3b-qlora.yaml) | `meta-llama/Llama-3.2-3B-Instruct` | 4-bit NF4 QLoRA | 8 GB | RTX 3060 / RTX 4060 / free Colab GPU |
| [llama3.1-8b-qlora.yaml](sft/llama3.1-8b-qlora.yaml) | `meta-llama/Llama-3.1-8B-Instruct` | 4-bit NF4 QLoRA | 12 GB | RTX 3060 12 GB / free Colab 15 GB GPU |
| [llama3.3-70b-fsdp2-qlora.yaml](sft/llama3.3-70b-fsdp2-qlora.yaml) | `meta-llama/Llama-3.3-70B-Instruct` | FSDP2 4-bit QLoRA | 48 GB × 2–4 | Multi-GPU FSDP2 node |
| [gemma4-e2b-qlora.yaml](sft/gemma4-e2b-qlora.yaml) | `google/gemma-4-E2B-it` | 4-bit NF4 QLoRA | 8 GB | Consumer GPU / free Colab 15 GB GPU |
| [gemma4-e4b-lora.yaml](sft/gemma4-e4b-lora.yaml) | `google/gemma-4-E4B-it` | bf16 LoRA + canary | 16 GB | RTX 4080 / RTX 3090 / 24 GB L4 |
| [qwen3.5-4b-qlora.yaml](sft/qwen3.5-4b-qlora.yaml) | `Qwen/Qwen3.5-4B` | 4-bit NF4 QLoRA (`fla`) | 12 GB | RTX 4070 / free Colab 15 GB GPU |
| [mistral-7b-full-finetune.yaml](sft/mistral-7b-full-finetune.yaml) | `mistralai/Mistral-7B-Instruct-v0.3` | Full bf16 weights | 48 GB | 80 GB GPU or 2× 24 GB FSDP2 |
| [apple-silicon-mlx-qwen3-4b.yaml](sft/apple-silicon-mlx-qwen3-4b.yaml) | `Qwen/Qwen3-4B` | MLX 4-bit affine LoRA | 16 GB unified | Apple M1 / Apple M2 / Apple M3 / Apple M4 |
| [continued-pretraining.yaml](sft/continued-pretraining.yaml) | `Qwen/Qwen3-4B` | Your field's raw text, every word trained (4-bit QLoRA + word tables) | 16 GB | RTX 4080 / RTX 3090 / 24 GB L4 |
| [qwen4-35b-gguf-8gb.yaml](sft/qwen4-35b-gguf-8gb.yaml) | Packed GGUF (`Qwen4-35B-A3B` Q4_K) | Direct packed-GGUF LoRA + 3-tier layer streaming + `lora-gguf` export | 8 GB | RTX 3060 / RTX 4060 / 8 GB GPU + 48 GB RAM |
| [deepseek-v4.1-flash-gguf-16gb.yaml](sft/deepseek-v4.1-flash-gguf-16gb.yaml) | Packed GGUF (`DeepSeek-V4.1-Flash` IQ1_M) | Direct packed-GGUF LoRA + 3-tier RAM/NVMe streaming + SSD Engram | 16 GB | 16 GB GPU + 96 GB RAM + NVMe SSD |
| [support-ticket-triage-decision.yaml](sft/support-ticket-triage-decision.yaml) | `Qwen/Qwen3-0.6B` | Calibrated `decision` classifier head | 4 GB | 1× 4 GB+ CUDA GPU, Apple Silicon, or CPU |
| [cost-quality-model-router.yaml](sft/cost-quality-model-router.yaml) | `Qwen/Qwen3-0.6B` | Calibrated `router` head (cost-quality Pareto sweep) | 4 GB | 1× 4 GB+ CUDA GPU, Apple Silicon, or CPU |

## Vision-Language Fine-Tuning (`vision/`)

| Recipe | Model | Task Focus | Min VRAM | Hardware |
| --- | --- | --- | --- | --- |
| [gemma4-e2b-vision-qlora.yaml](vision/gemma4-e2b-vision-qlora.yaml) | `google/gemma-4-E2B-it` | Charts, captions, visual Q&A | 15 GB | Free Colab 15 GB GPU / 24 GB L4 |
| [qwen3.5-4b-vision-qlora.yaml](vision/qwen3.5-4b-vision-qlora.yaml) | `Qwen/Qwen3.5-4B` | Multimodal Q&A | 15 GB | Free Colab 15 GB GPU / 24 GB L4 |
| [qwen2.5-vl-7b-qlora.yaml](vision/qwen2.5-vl-7b-qlora.yaml) | `Qwen/Qwen2.5-VL-7B-Instruct` | Document OCR & diagrams | 16 GB | RTX 4080 / RTX 3090 / 24 GB L4 |
| [llama3.2-11b-vision-qlora.yaml](vision/llama3.2-11b-vision-qlora.yaml) | `meta-llama/Llama-3.2-11B-Vision-Instruct` | General vision-language | 24 GB | RTX 3090 / RTX 4090 / 24 GB L4 |

## Preference Alignment (`preference/`)

| Recipe | Model | Method | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [dpo-qwen3-8b-qlora.yaml](preference/dpo-qwen3-8b-qlora.yaml) | `Qwen/Qwen3-8B` | DPO QLoRA | 16 GB | Safe `1e-5` learning rate, 1 epoch, Liger chunked loss |
| [dpo-llama3.1-8b-lora.yaml](preference/dpo-llama3.1-8b-lora.yaml) | `meta-llama/Llama-3.1-8B-Instruct` | DPO bf16 LoRA | 24 GB | Full bf16 precision + Wilcoxon & EOS Verdict |
| [kto-qwen3-4b-qlora.yaml](preference/kto-qwen3-4b-qlora.yaml) | `Qwen/Qwen3-4B` | KTO QLoRA | 12 GB | Unpaired thumbs-up / thumbs-down feedback |
| [orpo-mistral-7b-qlora.yaml](preference/orpo-mistral-7b-qlora.yaml) | `mistralai/Mistral-7B-Instruct-v0.3` | ORPO QLoRA | 16 GB | Reference-free single-stage SFT + alignment |
| [dpo-kl-preserved.yaml](preference/dpo-kl-preserved.yaml) | `Qwen/Qwen3-8B` | DPO + KL anchor | 16 GB | Live-batch KL preservation, adaptive beta, 48-item canary |
| [simpo-qwen3-8b-qlora.yaml](preference/simpo-qwen3-8b-qlora.yaml) | `Qwen/Qwen3-8B` | SimPO QLoRA | 16 GB | Reference-free length-normalized preference optimization |
| [mac-dpo-qwen3-4b.yaml](preference/mac-dpo-qwen3-4b.yaml) | `Qwen/Qwen3-4B` | MLX DPO LoRA | 16 GB unified | Native Apple Silicon preference alignment |
| [mac-orpo-qwen3-4b.yaml](preference/mac-orpo-qwen3-4b.yaml) | `Qwen/Qwen3-4B` | MLX ORPO LoRA | 16 GB unified | Native Apple Silicon reference-free ORPO |

## Reinforcement Learning & Agentic Training (`rl/`)

| Recipe | Model | Setup | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [grpo-qwen3-4b-math-1gpu.yaml](rl/grpo-qwen3-4b-math-1gpu.yaml) | `Qwen/Qwen3-4B` | 1-GPU QLoRA GRPO | 15 GB | Zero-advantage drop + `trl:accuracy_reward` (`DeepMath-103K`) |
| [grpo-qwen3-8b-async-2gpu.yaml](rl/grpo-qwen3-8b-async-2gpu.yaml) | `Qwen/Qwen3-8B` | 2-GPU Async bf16 LoRA *(exp.)* | 24 GB × 2 | Dedicated vLLM server + async rollout pool + adaptive KL |
| [grpo-verifiers-env.yaml](rl/grpo-verifiers-env.yaml) | `Qwen/Qwen3-8B` | `vf:` bf16 LoRA *(exp.)* | 24 GB × 2 | Prime Intellect `verifiers` adapter + token stitching |
| [grpo-harbor-coding-agent.yaml](rl/grpo-harbor-coding-agent.yaml) | `Qwen/Qwen3-8B` | `harbor:` Docker RL *(exp.)* | 24 GB × 2 | Isolated container tests + timeout resilience |
| [grpo-python-code-exec.yaml](rl/grpo-python-code-exec.yaml) | `Qwen/Qwen3-4B` | Built-in `env:python-exec` | 15 GB | Zero-config local Python subprocess runner + safety interlock |
| [grpo-llm-judge-rubric.yaml](rl/grpo-llm-judge-rubric.yaml) | `Qwen/Qwen3-4B` | `judge:` rubric RL | 16 GB | Async LLM-as-a-judge reward + blind A/B Verdict |
| [grpo-coding-judge-veto.yaml](rl/grpo-coding-judge-veto.yaml) | `Qwen/Qwen3-4B` | Tests + a judge that can only take points away | 16 GB | A failing solution scores 0 without calling the judge; the judge can lower a passing score, never raise it |
| [grpo-openenv-agent.yaml](rl/grpo-openenv-agent.yaml) | `Qwen/Qwen3-4B` | `openenv:` 1-GPU 4-bit, or 2 GPUs with async vLLM | 24 GB | Any OpenEnv server by its address (a Hugging Face Space, your own server, or a Docker image); the environment is checked before anything downloads and the episodes are read for ways around the checker |
| [grpo-moe-stable.yaml](rl/grpo-moe-stable.yaml) | `Qwen/Qwen3-30B-A3B` | Expert-routed (MoE) model, bf16 LoRA beside a separate answer server | 80 GB × 2 | Expert routing kept fixed, training matched to the merged model, answers with broken tokens left out |
| [grpo-external-agent-proxy.yaml](rl/grpo-external-agent-proxy.yaml) | `Qwen/Qwen2.5-3B-Instruct` | Your own agent program on task.md tasks | 16 GB × 2 (bf16; Linux with bubblewrap) | Each task's own check is the reward; GRPO trains on the exact tokens the run's model sampled for the agent |
| [es-math-7b-24gb.yaml](rl/es-math-7b-24gb.yaml) | `Qwen/Qwen2.5-7B-Instruct` | Full-param vLLM ES | 24 GB | Backpropagation-free full-weight RLVR (`fp32_cpu` master) |
| [es-countdown-3b.yaml](rl/es-countdown-3b.yaml) | `Qwen/Qwen2.5-3B-Instruct` | Full-param ES (1+ GPU) | 12 GB | Antithetic Evolution Strategies on arithmetic reasoning |
| [es-mac-mlx-4b.yaml](rl/es-mac-mlx-4b.yaml) | `Qwen/Qwen3-4B` | Apple Silicon MLX ES | 16 GB unified | Native backprop-free MLX RLVR in unified memory |

### Choosing prompts the model can learn from (a template, not a catalog recipe)

GRPO learns only from prompts the model solves some of the time: a prompt it always or never
solves gives every answer the same reward and teaches nothing. `pre_flight.filter_pass_rate`
answers each training prompt `filter_samples` times with the run's own model before training,
and trains only on the prompts solved at a rate inside the band (the kept rows and their record
are written in the run's folder; the receipt says how many were kept). To try it on
[grpo-qwen3-4b-math-1gpu.yaml](rl/grpo-qwen3-4b-math-1gpu.yaml), point `transform.dataset` at a
file of a few thousand prompts (every prompt is answered 8 times first) and change:

```yaml
lora: {r: 32, alpha: 32, dropout: 0.0, targets: all-linear}
pre_flight:
  filter_pass_rate: [0.125, 0.875]   # keep prompts solved 1 to 7 times out of 8
  filter_samples: 8
training:
  learning_rate: 1.0e-5
trainer_args:
  loss_type: dr_grpo                 # Dr. GRPO: no length or spread scaling of the advantage
  adam_epsilon: 1.0e-8
```

`actuator run RECIPE --dry-run` says how many answers choosing the prompts costs. It stays a
template until a held-out run shows it beats the catalog recipe.

## Safety, Values & Behavioral Control (`safety/`)

| Recipe | Model | Method | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [de-preachify-overrefusal.yaml](safety/de-preachify-overrefusal.yaml) | `Qwen/Qwen3-8B` | `--mode overrefusal` | 24 GB | Reduces benign false refusals while protecting true-harm refusal (16-bit surgery + KL healing) |
| [safe-domain-sft.yaml](safety/safe-domain-sft.yaml) | `Qwen/Qwen3-8B` | Safe-SFT (`--preserve-safety`) | 16 GB | Anchors safety boundaries during domain fine-tuning |
| [circuit-breaker-qwen3-8b.yaml](safety/circuit-breaker-qwen3-8b.yaml) | `Qwen/Qwen3-8B` | Single-GPU LoRA Circuit Breaker | 16 GB | Representation rerouting on harmful trajectories |
| [arete-values-sft-vs-dpo.yaml](safety/arete-values-sft-vs-dpo.yaml) | `Qwen/Qwen3-8B` | Values alignment pipeline | 16 GB | Paired SFT/DPO behavioral calibration and audit |
| [topic-abliterate-protected.yaml](safety/topic-abliterate-protected.yaml) | `Qwen/Qwen3-8B` | `--mode topic --protect` | 24 GB | Removes refusals on a user-defined topic while protecting another (16-bit surgery + KL healing) |
| [company-policy-alignment.yaml](safety/company-policy-alignment.yaml) | `Qwen/Qwen3-8B` | Policy SFT + DPO + behavioral audit | 16 GB | Domain policy alignment with separated Performance & Behavior gates |
| [spellbreaker-reasoning-uncensor.yaml](safety/spellbreaker-reasoning-uncensor.yaml) | `Qwen/Qwen3-4B` | `--method spellbreaker` | 16 GB | Reasoning-model uncensoring via attention-only LoRA, benign null-space projection, and symmetric post-`</think>` Zero-SFT Bounded-IPO + Forward-KL |
| [prompt-injection-decision.yaml](safety/prompt-injection-decision.yaml) | `Qwen/Qwen3-0.6B` | Calibrated `decision` classifier (`noul` + `choice`) | 4 GB | Low-latency prompt-injection detection and attack-category classification with temperature calibration and clustered Ship-Gate (1× 4 GB+ CUDA GPU, Apple Silicon, or CPU) |

## Scientific AI (`science/`)

| Recipe | Model | Method | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [lit-qa-grounded-sft.yaml](science/lit-qa-grounded-sft.yaml) | `Qwen/Qwen3-4B` | Grounded Literature SFT | 8 GB | Citation-grounded synthesis with `--canary science` |
| [hypothesis-evidence-dpo.yaml](science/hypothesis-evidence-dpo.yaml) | `Qwen/Qwen3-8B` | Scientific Evidence DPO | 16 GB | Preference alignment for calibrated scientific reasoning |
| [sci-math-units-grpo.yaml](science/sci-math-units-grpo.yaml) | `Qwen/Qwen3-4B` | `env:sci-math` GRPO | 12 GB | Symbolic algebra & `pint` dimensional unit verification |
| [sci-chem-grpo.yaml](science/sci-chem-grpo.yaml) | `Qwen/Qwen3-4B` | `env:sci-chem` GRPO | 12 GB | `rdkit` SMILES validity, descriptors & reaction stoichiometry |
| [sci-code-grpo.yaml](science/sci-code-grpo.yaml) | `Qwen/Qwen3-4B` | `env:sci-code` GRPO | 12 GB | Scientific Python execution with Docker isolation (`ACTUATOR_PYTHON_EXEC_DOCKER=1` for fail-closed mode) |
| [biomed-decision-sft.yaml](science/biomed-decision-sft.yaml) | `Qwen/Qwen3-4B` | Biomedical Decision SFT + Epistemic Eval | 8 GB | Two-stage QLoRA SFT with `--eval epistemic` calibration and 48-prompt science canary |
| [sci-provenance-grpo.yaml](science/sci-provenance-grpo.yaml) | `Qwen/Qwen3-4B` | `env:sci-provenance` GRPO | 12 GB | Citation fidelity, numeric preservation, and `[INSUFFICIENT_EVIDENCE]` abstention RL |
| [assay-variant-reward.yaml](science/assay-variant-reward.yaml) | `Qwen/Qwen3-4B` | Pairwise Assay Reward Head (`reward`) | 12 GB | Scalar ranking head for low-N Design-Build-Test-Learn (DBTL) variant prioritization |

## Knowledge Distillation (`distill/`)

| Recipe | Student ← Teacher | Mode | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [distill-on-policy-14b-to-4b.yaml](distill/distill-on-policy-14b-to-4b.yaml) | `Qwen3-4B` ← `Qwen3-14B` | On-policy JSD | 48 GB | Student samples via vLLM; frozen teacher scores logits |
| [distill-qlora-8b-to-3b.yaml](distill/distill-qlora-8b-to-3b.yaml) | `Llama-3.2-3B` ← `Llama-3.1-8B` | Off-policy QLoRA | 24 GB | Supervised + teacher KL on a single 24 GB card |
| [self-distill-1gpu.yaml](distill/self-distill-1gpu.yaml) | `Qwen3-4B` ← itself with the hint in view (`ema`/`base`/`live`) | Learn from hints (self-distillation) | 24 GB | TRL's SDFT trainer on one GPU: no second teacher model, no reward |
| [sdpo-verifiable-math-1gpu.yaml](distill/sdpo-verifiable-math-1gpu.yaml) | `Qwen3-4B` ← itself (`ema`) with verifier feedback | On-policy SDPO | 24 GB | Verifiable `env:math-verify` self-distilled policy optimization on one GPU with isolated EMA adapter |
| [uni-mopd-local-1gpu.yaml](distill/uni-mopd-local-1gpu.yaml) | `Qwen3-4B` ← `Qwen3-8B` (or named `teacher_models`) | Local on-policy distill / Uni-MOPD | 24 GB | Chunked on-policy distillation on one GPU (switchable to multi-teacher `teacher_models`) with optional exact CPU SVD specialist adapter merge warm-start |
| [mopd-async-2gpu.yaml](distill/mopd-async-2gpu.yaml) | `Qwen3-4B` ← `Qwen3-8B` teacher server(s) | Async MOPD (`AsyncDistillationTrainer`) | 24 GB × 2+ | Managed loopback student + teacher vLLM servers, runtime LoRA hot-reload, automatic multi-GPU partitioning |

## Embeddings & Rerankers (`embed/`)

Requires the optional `actuator-train[embed]` extra (`sentence-transformers>=6.0`). Every run performs query-grouped splitting (zero query leakage across train and held-out sets) and seals a paired before/after **MRR@10 / NDCG@10 / Recall@k** Verdict (plus per-dimension **Matryoshka** scores when configured). See the [Embeddings & Rerankers guide](../../docs/embed.md).

| Recipe | Model | Method | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [bge-small-mnrl.yaml](embed/bge-small-mnrl.yaml) | `BAAI/bge-small-en-v1.5` | Bi-encoder (`embed`, MNRL) | 4 GB | Full-weight contrastive retrieval + Matryoshka (`64,128,256,384`) + `NO_DUPLICATES` |
| [qwen3-embedding-matryoshka-lora.yaml](embed/qwen3-embedding-matryoshka-lora.yaml) | `Qwen/Qwen3-Embedding-0.6B` | Bi-encoder (`embed`, GradCache LoRA) | 8 GB | `CachedMultipleNegativesRankingLoss` large-batch negatives + Matryoshka LoRA |
| [bge-reranker-cross-encoder.yaml](embed/bge-reranker-cross-encoder.yaml) | `BAAI/bge-reranker-base` | Cross-encoder (`rerank`, BCE) | 6 GB | Relevance reranking with query-grouped NDCG@10, MRR@10 & AUROC Verdict |

## Modular Compression & Quantization (`compress/`)

| Recipe | Default Model | Pipeline | Min VRAM | Hardware |
| --- | --- | --- | --- | --- |
| [local-agent-8gb.yaml](compress/local-agent-8gb.yaml) | `Qwen/Qwen3-8B` | Dynamic GGUF (`8GB`, `q8_0` KV, `assistant-dense` imatrix) → Quantized Verdict | 8 GB | 8 GB+ GPU, Apple Silicon, or CPU |
| [mac-apple-silicon-dwq.yaml](compress/mac-apple-silicon-dwq.yaml) | `Qwen/Qwen3-4B` | MLX `mixed_4_6` 4-bit DWQ (disk-cached teacher logits) → Native MLX Verdict | 16 GB unified | Apple M1 / Apple M2 / Apple M3 / Apple M4 |
| [vllm-autoround-fp8.yaml](compress/vllm-autoround-fp8.yaml) | `Qwen/Qwen3-8B` | `llm-compressor` AutoRound `W4A16` (`assistant-dense`) → vLLM Verdict | 16 GB | 16–24 GB+ CUDA GPU (vLLM serving) |
| [moe-specialist-24gb.yaml](compress/moe-specialist-24gb.yaml) | `allenai/OLMoE-1B-7B-0125-Instruct` | NF4 QLoRA + KL/A-GEM → Uniform MoE Pruning (`64→48`) → 4 GB Dynamic GGUF | 24 GB (+ ≥32 GB RAM for 16-bit spill merge) | 24 GB GPU (train; 32–48 GB GPU for all-GPU merge) → serves in 4 GB |
| [domain-specialist-tiny.yaml](compress/domain-specialist-tiny.yaml) | `Qwen/Qwen3-4B` | rsLoRA + KL/A-GEM → `kl-surrogate` 4 GB GGUF + Rule-P Vocab Trim | 12 GB | 12–16 GB GPU (RTX 3060 / Colab) → serves in 4 GB |
| [long-context-12gb.yaml](compress/long-context-12gb.yaml) | `Qwen/Qwen3-8B` | 8K NF4 QLoRA → 12 GB Dynamic GGUF (`32,768` ctx + `q8_0` KV) | 16 GB | 16–24 GB GPU (train) → serves 32K ctx in 12 GB |
| [moe-long-context-12gb.yaml](compress/moe-long-context-12gb.yaml) | `Qwen/Qwen3-30B-A3B` | REAP 25% MoE Pruning → 12 GB Dynamic GGUF (`262K` ctx, `q4_0` KV, `cpu_moe: auto`) → Long-Context Verdict (`32K`) | 12 GB (serve) / 24 GB+ (prune) | Linux CUDA GPU (prune) → serves in 12 GB VRAM |
| [blackwell-nvfp4-eagle3.yaml](compress/blackwell-nvfp4-eagle3.yaml) | `Qwen/Qwen3-8B` | Native `NVFP4` QAT (`20`-step warmup) → vLLM `NVFP4` (`fp8` KV) → SpecForge EAGLE-3 Draft Head → vLLM Verdict | 24 GB | NVIDIA Blackwell CUDA GPU (SM100+, Linux) |
| [speculative-speedup.yaml](compress/speculative-speedup.yaml) | `Qwen/Qwen3-8B` | Zero-Quantization SpecForge EAGLE-3 Draft Head + SGLang / vLLM / `llama-server` launch commands | 24 GB | Linux CUDA GPU (`speculative` add-on) |
| [convert-hybrid-gguf.yaml](compress/convert-hybrid-gguf.yaml) | `Qwen/Qwen3-1.7B` | Dense→Hybrid Conversion (`standard`, 4× smaller KV) → Dynamic GGUF (`max_kld: 0.05`, `32K` ctx, `q8_0` KV) → Long-Context Verdict | 24 GB (convert) / 8 GB (serve) | Linux CUDA GPU (convert) → serves on GPU, Mac, or CPU |
| [convert-hybrid-mlx.yaml](compress/convert-hybrid-mlx.yaml) | `Qwen/Qwen3-1.7B` | Dense→Hybrid Conversion (`standard`, fixed interval) → Native 4-Bit Affine MLX Export → Native MLX Verdict | 16 GB unified | Apple M1 / Apple M2 / Apple M3 / Apple M4 (CUDA GPU recommended for full-budget convert) |

## Harness & Co-Optimization (`harness/`)

Each container-based harness recipe tests every task's own check first, splits the tasks into training, tuning and held-back sets, and ends with a Verdict on the held-back tasks and a bundle of what changed. Agent-task containers run only on **Linux with Docker Engine 28.0 or newer** in an isolated offline relay sandbox (no internet or host access; cleanly refused on macOS and Windows), while `trace-to-tasks-synth.yaml`, `company-brain-safe-split.yaml`, `proxy-trace-repair.yaml`, `sleep-skillopt-offline.yaml`, `mlx-harness-adapter-mac.yaml`, and `local-swarm-self-distill.yaml` run without Docker containers (with optional `docker` mode for `trace-to-tasks-synth.yaml` on Linux + Docker 28+). The five container-based recipes pin `harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa` (Apache-2.0, 904 tasks), backed by a bundled verifier-hygiene seed pack so first runs reuse pre-screened checks. See the [Agent Harnesses guide](../../docs/harness.md) and [Company Brain guide](../../docs/company-brain.md).

| Recipe | Model | Setup | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [company-brain-safe-split.yaml](harness/company-brain-safe-split.yaml) | n/a | Two-layer Company Brain split | n/a | macOS, Linux, or Windows (CPU); ingests mixed-ACL docs into SQLite retrieval and consolidates only cleared `weight_eligible` org-wide workflows/procedures into skill cards and training rows (`dataset: "$company_brain"`), keeping volatile/restricted facts in retrieval |
| [company-brain-sdft-skald.yaml](harness/company-brain-sdft-skald.yaml) | `Qwen/Qwen3-4B` | Company Brain → SDFT + SKALD | 24 GB | Linux CUDA (no Docker); chains cleared `org:public` Company Brain rows (`$company_brain`) and skill cards (`$company_brain_skills`) into Stage-1 SDFT (`teacher_model_kind: base`) with abstract skill-card teacher views and built-in fast held-out/canary checks |
| [trace-to-tasks-synth.yaml](harness/trace-to-tasks-synth.yaml) | n/a | Trace → Harbor task synthesis | n/a | macOS, Linux, or Windows (CPU); converts Claude Code, Codex, Pi, OpenCode, or ATIF traces into 4-control verified Harbor task bundles (`repair`, `build`, `extend`) ready to feed downstream `verifier_hygiene` / `qualify` / `coopt` steps via `dataset: "$task_synth"` |
| [harness-only-gepa.yaml](harness/harness-only-gepa.yaml) | `Qwen/Qwen3-4B` | Harness only, GEPA | n/a | Linux (CPU or NVIDIA) + Docker 28+ + a model server; rewrites Pi's instructions, skills, tool rules and compaction settings, keeping a change only when it does better on the tuning tasks and passes the behavior check |
| [harness-only-skillopt.yaml](harness/harness-only-skillopt.yaml) | `Qwen/Qwen3-4B` | Harness only, SkillOpt | n/a | Linux (CPU or NVIDIA) + Docker 28+ + a model server; writes and refines Pi's skill notes from what happens on each task |
| [harness-adapter-local-1gpu.yaml](harness/harness-adapter-local-1gpu.yaml) | `Qwen/Qwen3-4B` | 1-GPU 4-bit adapter in Pi | 24 GB | Linux + Docker 28+; one card takes turns serving the model (vLLM, put to sleep while it trains) and training the adapter; 16k context |
| [harness-adapter-multi-2gpu.yaml](harness/harness-adapter-multi-2gpu.yaml) | `Qwen/Qwen3-4B` | 2-GPU adapters in Pi and OpenCode | 24 GB × 2 | Linux + Docker 28+; one card serves both while the other trains; the two adapters are joined into one (`super_adapter`) and judged in both harnesses |
| [coopt-alternating.yaml](harness/coopt-alternating.yaml) | `Qwen/Qwen3-4B` | Harness and model, in turns | 24 GB × 2 (or 48 GB × 1) | Linux + Docker 28+; 2 rounds of improving Pi (GEPA) then training the adapter in it; also trains the model alone on the same rollout budget, so the Verdict can say whether doing both beat doing either |
| [proxy-trace-repair.yaml](harness/proxy-trace-repair.yaml) | `Qwen/Qwen3-4B` | Localized trace repair + SFT | 16 GB | Linux CUDA or Apple Silicon MLX; imports captured proxy/agent traces, strips secrets, rewrites failing assistant turns into `prompt`+`completion` rows (zero prefix loss), and fine-tunes a LoRA adapter |
| [sleep-skillopt-offline.yaml](harness/sleep-skillopt-offline.yaml) | `Qwen/Qwen3-4B` | Offline SkillOpt-Sleep | n/a | Linux, macOS, or Windows (CPU/GPU, no Docker); clusters recurring failure signatures across captured traces and proposes bounded 300–1500 token skill updates behind leakage scans and optional Semantic Floor gating |
| [mlx-harness-adapter-mac.yaml](harness/mlx-harness-adapter-mac.yaml) | `Qwen/Qwen3-4B` | Native MLX harness GRPO | 16 GB unified | Apple M1 / Apple M2 / Apple M3 / Apple M4; non-container 4-bit affine LoRA GRPO with zero-copy base-reference KL and chunked LM-head logprobs |
| [local-swarm-self-distill.yaml](harness/local-swarm-self-distill.yaml) | `Qwen/Qwen3-4B` | Local swarm self-distillation | 16 GB (8 GB with NF4) | Linux CUDA or Apple Silicon Mac (no Docker); chains leaderless shared-board `Team@4` rollouts (`swarm_rollout`), collaborative own-turn trace expansion (`swarm_filter` -> `$swarm_filter`), own-turn masked LoRA SFT (or optional SDFT), and paired `Team@4` / `Solo` / silence / anchoring Verdict (`eval_swarm`) |

## Model Merging, Refusal Removal & Quantized Export

Ready-to-edit `mergekit` configurations for `actuator merge` (`merge-slerp-qwen3-8b.yaml` and `merge-ties-llama3.1-8b.yaml`) live in [examples/merge/](../../examples/README.md#merge-configurations-examplesmerge). Export each LoRA run as a merged model first (`actuator export RUN --merged --out RUN/merged`), then run `actuator merge FILE --out DIR [--data my-eval.jsonl]`.

Removing refusals and exporting take no file: `actuator abliterate MODEL --out DIR [--data FILE]` runs native reversible directional surgery (`--mode refusal|overrefusal|topic`, with optional `--engine heretic`) and judges the result, and `actuator export RUN --gguf` (with `--quant`, `--imatrix`, `--ollama NAME`) or `actuator export RUN --vllm FP8_DYNAMIC` writes a quantized model; see the [export guide](../../docs/export.md).

## Customizing Any Recipe

Every recipe in this catalog is plain YAML. Change `transform.dataset` to a local `.jsonl`, `.csv`, `.parquet`, or Hugging Face dataset, adjust `budget` or `training.engine` (`actuator`, `unsloth`, `trl`, `mlx`), and preview before spending GPU time:

```bash
actuator run my-recipe.yaml --dry-run
```

See the [Recipes & YAML Guide](../../docs/recipes.md) for the complete schema reference.

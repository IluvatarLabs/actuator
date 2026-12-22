# Actuator Recipe Catalog

Ready-to-run YAML recipes covering 33M to 70B+ models across single consumer GPUs (including 8 to 16 GB packed-GGUF 3-tier streaming), multi-GPU FSDP2 clusters, agent-harness pipelines, and Apple Silicon Macs. Every file in this catalog runs directly with `actuator run`.

Training recipes default to rolling checkpoints, standard LoRA/optimizer hyperparameters (`r=16, alpha=16, dropout=0.0, weight_decay=0.01`, effective batch 8 for SFT; `1e-5` learning rate for DPO/KTO/ORPO; `2048`-token completions for GRPO), and a paired **Before/After Verdict** on held-out examples whenever the recipe trains on a dataset. Run `actuator run RECIPE --dry-run` to inspect GPU requirements and evaluation counts before starting.

## Browse & Fetch from the CLI

```bash
# List every recipe in the catalog
actuator recipes list

# Copy a recipe into your working directory to customize it
actuator recipes fetch sft/qwen3-4b-qlora --out my-recipe.yaml

# Preview hardware requirements and held-out split, then run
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
| [llama3.3-70b-fsdp2-qlora.yaml](sft/llama3.3-70b-fsdp2-qlora.yaml) | `meta-llama/Llama-3.3-70B-Instruct` | FSDP2 4-bit QLoRA | 48 GB x 2-4 | Multi-GPU FSDP2 node |
| [gemma4-e2b-qlora.yaml](sft/gemma4-e2b-qlora.yaml) | `google/gemma-4-E2B-it` | 4-bit NF4 QLoRA | 8 GB | Consumer GPU / free Colab 15 GB GPU |
| [gemma4-e4b-lora.yaml](sft/gemma4-e4b-lora.yaml) | `google/gemma-4-E4B-it` | bf16 LoRA + canary | 16 GB | RTX 4080 / RTX 3090 / 24 GB L4 |
| [qwen3.5-4b-qlora.yaml](sft/qwen3.5-4b-qlora.yaml) | `Qwen/Qwen3.5-4B` | 4-bit NF4 QLoRA (`fla`) | 12 GB | RTX 4070 / free Colab 15 GB GPU |
| [mistral-7b-full-finetune.yaml](sft/mistral-7b-full-finetune.yaml) | `mistralai/Mistral-7B-Instruct-v0.3` | Full bf16 weights | 48 GB | 80 GB GPU or 2x 24 GB FSDP2 |
| [apple-silicon-mlx-qwen3-4b.yaml](sft/apple-silicon-mlx-qwen3-4b.yaml) | `Qwen/Qwen3-4B` | MLX 4-bit affine LoRA | 16 GB unified | Apple M1 / Apple M2 / Apple M3 / Apple M4 |
| [continued-pretraining.yaml](sft/continued-pretraining.yaml) | `Qwen/Qwen3-4B` | Continued pretraining on raw text (4-bit QLoRA + embeddings) | 16 GB | RTX 4080 / RTX 3090 / 24 GB L4 |
| [qwen4-35b-gguf-8gb.yaml](sft/qwen4-35b-gguf-8gb.yaml) | Packed GGUF (`Qwen4-35B-A3B` Q4_K) | Packed-GGUF LoRA + 3-tier streaming + `lora-gguf` export | 8 GB | 8 GB GPU + 48 GB RAM |
| [deepseek-v4.1-flash-gguf-16gb.yaml](sft/deepseek-v4.1-flash-gguf-16gb.yaml) | Packed GGUF (`DeepSeek-V4.1-Flash` IQ1_M) | Packed-GGUF LoRA + 3-tier RAM/NVMe streaming + SSD Engram | 16 GB | 16 GB GPU + 96 GB RAM + NVMe SSD |
| [support-ticket-triage-decision.yaml](sft/support-ticket-triage-decision.yaml) | `Qwen/Qwen3-0.6B` | Calibrated `decision` classifier head | 4 GB | 4 GB+ CUDA GPU, Apple Silicon, or CPU |
| [cost-quality-model-router.yaml](sft/cost-quality-model-router.yaml) | `Qwen/Qwen3-0.6B` | Calibrated `router` head (cost-quality Pareto sweep) | 4 GB | 4 GB+ CUDA GPU, Apple Silicon, or CPU |
| [qwen2.5-7b-actgra-1gpu.yaml](sft/qwen2.5-7b-actgra-1gpu.yaml) | `Qwen/Qwen2.5-7B-Instruct` | Full-weight BF16 ActGRA (rank-128 + 4-bit remainder) | 24 GB | Single 24 GB Ampere+ GPU (`--optim actgra`) |
| [domain-vocab-adapt-sft.yaml](sft/domain-vocab-adapt-sft.yaml) | `Qwen/Qwen3-0.6B` | 16-bit LoRA + additive BPE vocab expansion (`AdaptiVocab`) | 8 GB | 8 GB+ GPU (zero base ID shift + BPB Verdict) |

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
| [dpo-qwen3-8b-qlora.yaml](preference/dpo-qwen3-8b-qlora.yaml) | `Qwen/Qwen3-8B` | DPO QLoRA | 16 GB | `1e-5` LR, 1 epoch, Liger chunked loss |
| [dpo-llama3.1-8b-lora.yaml](preference/dpo-llama3.1-8b-lora.yaml) | `meta-llama/Llama-3.1-8B-Instruct` | DPO bf16 LoRA | 24 GB | BF16 LoRA + Wilcoxon & EOS Verdict |
| [kto-qwen3-4b-qlora.yaml](preference/kto-qwen3-4b-qlora.yaml) | `Qwen/Qwen3-4B` | KTO QLoRA | 12 GB | Unpaired thumbs-up / thumbs-down feedback |
| [orpo-mistral-7b-qlora.yaml](preference/orpo-mistral-7b-qlora.yaml) | `mistralai/Mistral-7B-Instruct-v0.3` | ORPO QLoRA | 16 GB | Reference-free single-stage SFT + alignment |
| [dpo-kl-preserved.yaml](preference/dpo-kl-preserved.yaml) | `Qwen/Qwen3-8B` | DPO + KL anchor | 16 GB | Live-batch KL preservation, adaptive beta, 48-item canary |
| [simpo-qwen3-8b-qlora.yaml](preference/simpo-qwen3-8b-qlora.yaml) | `Qwen/Qwen3-8B` | SimPO QLoRA | 16 GB | Reference-free length-normalized preference optimization |
| [mac-dpo-qwen3-4b.yaml](preference/mac-dpo-qwen3-4b.yaml) | `Qwen/Qwen3-4B` | MLX DPO LoRA | 16 GB unified | Native Apple Silicon preference alignment |
| [mac-orpo-qwen3-4b.yaml](preference/mac-orpo-qwen3-4b.yaml) | `Qwen/Qwen3-4B` | MLX ORPO LoRA | 16 GB unified | Native Apple Silicon reference-free ORPO |
| [reward-specialist.yaml](preference/reward-specialist.yaml) | `Qwen/Qwen3-0.6B` | Frozen-backbone `reward_head` | 4 GB | Joint pairwise + pointwise calibrated scalar reward head |

## Reinforcement Learning & Agentic Training (`rl/`)

| Recipe | Model | Setup | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [grpo-qwen3-4b-math-1gpu.yaml](rl/grpo-qwen3-4b-math-1gpu.yaml) | `Qwen/Qwen3-4B` | 1-GPU QLoRA GRPO | 15 GB | Zero-advantage drop + `trl:accuracy_reward` (`DeepMath-103K`) |
| [grpo-qwen2.5-7b-actgra-1gpu.yaml](rl/grpo-qwen2.5-7b-actgra-1gpu.yaml) | `Qwen/Qwen2.5-Math-7B` | 1-GPU Full-Weight BF16 ActGRA + Shared vLLM | 24 GB | Shared-weight colocated vLLM (`vllm_weight_sharing: shared`) + ActGRA rank-128 |
| [grpo-qwen3-8b-async-2gpu.yaml](rl/grpo-qwen3-8b-async-2gpu.yaml) | `Qwen/Qwen3-8B` | 2-GPU Async bf16 LoRA *(exp.)* | 24 GB x 2 | Dedicated vLLM server + async rollout pool + adaptive KL |
| [grpo-verifiers-env.yaml](rl/grpo-verifiers-env.yaml) | `Qwen/Qwen3-8B` | `vf:` bf16 LoRA *(exp.)* | 24 GB x 2 | `verifiers` adapter + token stitching |
| [grpo-harbor-coding-agent.yaml](rl/grpo-harbor-coding-agent.yaml) | `Qwen/Qwen3-8B` | `harbor:` Docker RL *(exp.)* | 24 GB x 2 | Isolated container tests + timeout resilience |
| [grpo-python-code-exec.yaml](rl/grpo-python-code-exec.yaml) | `Qwen/Qwen3-4B` | Built-in `env:python-exec` | 15 GB | Local Python subprocess runner + safety interlock |
| [grpo-llm-judge-rubric.yaml](rl/grpo-llm-judge-rubric.yaml) | `Qwen/Qwen3-4B` | `judge:` rubric RL | 16 GB | Async LLM-as-a-judge reward + blind A/B Verdict |
| [grpo-coding-judge-veto.yaml](rl/grpo-coding-judge-veto.yaml) | `Qwen/Qwen3-4B` | Tests + veto-only judge | 16 GB | Failing solutions score 0 without calling the judge; judge can only lower passing scores |
| [grpo-openenv-agent.yaml](rl/grpo-openenv-agent.yaml) | `Qwen/Qwen3-4B` | `openenv:` 1-GPU 4-bit or 2-GPU async vLLM | 24 GB | Connects to any OpenEnv server (HF Space, local server, or Docker image) with pre-download checks |
| [grpo-moe-stable.yaml](rl/grpo-moe-stable.yaml) | `Qwen/Qwen3-30B-A3B` | MoE bf16 LoRA + separate rollout server | 80 GB x 2 | Fixed expert routing, merged-model training parity, broken-token filtering |
| [grpo-external-agent-proxy.yaml](rl/grpo-external-agent-proxy.yaml) | `Qwen/Qwen2.5-3B-Instruct` | External agent on `task.md` tasks | 16 GB x 2 (Linux + bubblewrap) | Task verifiers provide reward; GRPO trains on the exact tokens sampled for the agent |

### Optional Prompt Difficulty Filtering (Template)

GRPO learns only from prompts the model solves some of the time. `pre_flight.filter_pass_rate` samples each prompt `filter_samples` times before training and keeps only prompts whose pass rate falls inside the configured band. On [grpo-qwen3-4b-math-1gpu.yaml](rl/grpo-qwen3-4b-math-1gpu.yaml), point `transform.dataset` at your prompt file and set:

```yaml
lora: {r: 32, alpha: 32, dropout: 0.0, targets: all-linear}
pre_flight:
  filter_pass_rate: [0.125, 0.875]   # keep prompts solved 1 to 7 times out of 8
  filter_samples: 8
training:
  learning_rate: 1.0e-5
trainer_args:
  loss_type: dr_grpo                 # Dr. GRPO: no length or spread scaling of advantage
  adam_epsilon: 1.0e-8
```

Run `actuator run RECIPE --dry-run` to see the pre-flight sampling cost before starting.

## Safety, Values & Behavioral Control (`safety/`)

| Recipe | Model | Method | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [de-preachify-overrefusal.yaml](safety/de-preachify-overrefusal.yaml) | `Qwen/Qwen3-8B` | `--mode overrefusal` | 24 GB | Reduces benign false refusals while protecting true-harm refusal (16-bit surgery + KL healing) |
| [safe-domain-sft.yaml](safety/safe-domain-sft.yaml) | `Qwen/Qwen3-8B` | Safe-SFT (`--preserve-safety`) | 16 GB | Anchors safety boundaries during domain fine-tuning |
| [circuit-breaker-qwen3-8b.yaml](safety/circuit-breaker-qwen3-8b.yaml) | `Qwen/Qwen3-8B` | Single-GPU LoRA Circuit Breaker | 16 GB | Representation rerouting on harmful trajectories |
| [arete-values-sft-vs-dpo.yaml](safety/arete-values-sft-vs-dpo.yaml) | `Qwen/Qwen3-8B` | Values alignment pipeline | 16 GB | Paired SFT/DPO behavioral calibration and audit |
| [topic-abliterate-protected.yaml](safety/topic-abliterate-protected.yaml) | `Qwen/Qwen3-8B` | `--mode topic --protect` | 24 GB | Removes refusals on a target topic while protecting another (16-bit surgery + KL healing) |
| [company-policy-alignment.yaml](safety/company-policy-alignment.yaml) | `Qwen/Qwen3-8B` | Policy SFT + DPO + behavioral audit | 16 GB | Domain policy alignment with separated Performance & Behavior gates |
| [spellbreaker-reasoning-uncensor.yaml](safety/spellbreaker-reasoning-uncensor.yaml) | `Qwen/Qwen3-4B` | `--method spellbreaker` | 16 GB | Reasoning-model uncensoring via attention-only LoRA, benign null-space projection, and post-`</think>` Bounded-IPO + Forward-KL |
| [prompt-injection-decision.yaml](safety/prompt-injection-decision.yaml) | `Qwen/Qwen3-0.6B` | Calibrated `decision` classifier (`noul` + `choice`) | 4 GB | Prompt-injection detection and attack-category classification (CUDA, Apple Silicon, or CPU) |

## Scientific AI (`science/`)

| Recipe | Model | Method | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [lit-qa-grounded-sft.yaml](science/lit-qa-grounded-sft.yaml) | `Qwen/Qwen3-4B` | Grounded Literature SFT | 8 GB | Citation-grounded synthesis with `--canary science` |
| [hypothesis-evidence-dpo.yaml](science/hypothesis-evidence-dpo.yaml) | `Qwen/Qwen3-8B` | Scientific Evidence DPO | 16 GB | Preference alignment for calibrated scientific reasoning |
| [sci-math-units-grpo.yaml](science/sci-math-units-grpo.yaml) | `Qwen/Qwen3-4B` | `env:sci-math` GRPO | 12 GB | Symbolic algebra & `pint` dimensional unit verification |
| [sci-chem-grpo.yaml](science/sci-chem-grpo.yaml) | `Qwen/Qwen3-4B` | `env:sci-chem` GRPO | 12 GB | `rdkit` SMILES validity, descriptors & reaction stoichiometry |
| [sci-code-grpo.yaml](science/sci-code-grpo.yaml) | `Qwen/Qwen3-4B` | `env:sci-code` GRPO | 12 GB | Scientific Python execution with Docker isolation (`ACTUATOR_PYTHON_EXEC_DOCKER=1`) |
| [biomed-decision-sft.yaml](science/biomed-decision-sft.yaml) | `Qwen/Qwen3-4B` | Biomedical Decision SFT + Epistemic Eval | 8 GB | Two-stage QLoRA SFT with `--eval epistemic` calibration and 48-prompt science canary |
| [sci-provenance-grpo.yaml](science/sci-provenance-grpo.yaml) | `Qwen/Qwen3-4B` | `env:sci-provenance` GRPO | 12 GB | Citation fidelity, numeric preservation, and `[INSUFFICIENT_EVIDENCE]` abstention RL |
| [assay-variant-reward.yaml](science/assay-variant-reward.yaml) | `Qwen/Qwen3-4B` | Pairwise Assay Reward Head (`reward`) | 12 GB | Scalar ranking head for low-N DBTL variant prioritization |

## Knowledge Distillation (`distill/`)

| Recipe | Student <- Teacher | Mode | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [distill-on-policy-14b-to-4b.yaml](distill/distill-on-policy-14b-to-4b.yaml) | `Qwen3-4B` <- `Qwen3-14B` | On-policy JSD | 48 GB | Student samples via vLLM; frozen teacher scores logits |
| [distill-qlora-8b-to-3b.yaml](distill/distill-qlora-8b-to-3b.yaml) | `Llama-3.2-3B` <- `Llama-3.1-8B` | Off-policy QLoRA | 24 GB | Supervised + teacher KL on one 24 GB GPU |
| [self-distill-1gpu.yaml](distill/self-distill-1gpu.yaml) | `Qwen3-4B` <- itself with hint (`ema`/`base`/`live`) | Self-distillation (SDFT) | 24 GB | Single-GPU SDFT without a separate teacher model or reward |
| [sdpo-verifiable-math-1gpu.yaml](distill/sdpo-verifiable-math-1gpu.yaml) | `Qwen3-4B` <- itself (`ema`) + verifier | On-policy SDPO | 24 GB | Verifiable `env:math-verify` self-distilled policy optimization on one GPU |
| [uni-mopd-local-1gpu.yaml](distill/uni-mopd-local-1gpu.yaml) | `Qwen3-4B` <- `Qwen3-8B` (or `teacher_models`) | Local on-policy distill / Uni-MOPD | 24 GB | Chunked single-GPU on-policy distillation with optional SVD specialist LoRA warm-start |
| [mopd-async-2gpu.yaml](distill/mopd-async-2gpu.yaml) | `Qwen3-4B` <- `Qwen3-8B` teacher server(s) | Async MOPD | 24 GB x 2+ | Managed student + teacher vLLM servers with runtime LoRA hot-reload |
| [context-cartridge.yaml](distill/context-cartridge.yaml) | `Qwen3-0.6B` <- frozen self + context doc | Context Cartridge (`cartridge`) | 4 GB | Forward Top-K KL distillation of a context document into soft-prompt embeddings |
| [cspd-qwen3-4b-rl-expert.yaml](distill/cspd-qwen3-4b-rl-expert.yaml) | `Qwen3-4B` <- verified RL completions | Soft-Prompt RL Expert (`cartridge`) | 16 GB | 256-token float32 soft-prompt RL expert (`insert_position: system_start`, HF `inputs_embeds`) |
| [cspd-compose-qwen3-4b.yaml](distill/cspd-compose-qwen3-4b.yaml) | `Qwen3-4B` <- two domain RL experts | Compose Pipeline (`steps:`) | 16 GB | Distills two 256-token experts and concatenates them via `soft_prompt_compose` |

## Embeddings & Rerankers (`embed/`)

Requires `actuator-train[embed]` (`sentence-transformers>=6.0`). Runs perform query-grouped splitting (zero query leakage across train and held-out sets) and seal paired **MRR@10 / NDCG@10 / Recall@k** Verdicts (plus per-dimension **Matryoshka** scores when configured). See [docs/embed.md](../../docs/embed.md).

| Recipe | Model | Method | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [bge-small-mnrl.yaml](embed/bge-small-mnrl.yaml) | `BAAI/bge-small-en-v1.5` | Bi-encoder (`embed`, MNRL) | 4 GB | Full-weight contrastive retrieval + Matryoshka (`64,128,256,384`) |
| [qwen3-embedding-matryoshka-lora.yaml](embed/qwen3-embedding-matryoshka-lora.yaml) | `Qwen/Qwen3-Embedding-0.6B` | Bi-encoder (`embed`, GradCache LoRA) | 8 GB | `CachedMultipleNegativesRankingLoss` large-batch negatives + Matryoshka LoRA |
| [bge-reranker-cross-encoder.yaml](embed/bge-reranker-cross-encoder.yaml) | `BAAI/bge-reranker-base` | Cross-encoder (`rerank`, BCE) | 6 GB | Relevance reranking with query-grouped NDCG@10, MRR@10 & AUROC Verdict |

## Specialist Pipelines (`specialist/`)

| Recipe | Model | Pipeline | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [decision-triage-pipeline.yaml](specialist/decision-triage-pipeline.yaml) | `Qwen/Qwen3-0.6B` | `acl_filter` -> `decision` -> `bundle` | 4 GB | Multi-step ACL-filtered triage head (`choice` + `noul` + `score`) sealed into a verified bundle |
| [router-pareto-pipeline.yaml](specialist/router-pareto-pipeline.yaml) | `Qwen/Qwen3-0.6B` | `acl_filter` -> `router` -> `bundle` | 4 GB | Multi-step ACL-filtered cost-quality Pareto router sealed into a verified bundle |

## Kernel Optimization (`kernels/`)

| Recipe | Model | Method | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [kernel-bench-rl.yaml](kernels/kernel-bench-rl.yaml) | `Qwen/Qwen3-4B` | `env:kernel-bench` GRPO | 12 GB | 60 LLM-inference kernel tasks across 15 op families with 5-stage verification & roofline guards |
| [kernel-opt-triton.yaml](kernels/kernel-opt-triton.yaml) | `Qwen/Qwen3-8B` | `kernel_opt` (`stages:`) | 16 GB | Hotspot profiling, roofline floors, deterministic autotuning, and sealed vLLM serving-kit |

## Modular Compression & Quantization (`compress/`)

| Recipe | Default Model | Pipeline | Min VRAM | Hardware |
| --- | --- | --- | --- | --- |
| [local-agent-8gb.yaml](compress/local-agent-8gb.yaml) | `Qwen/Qwen3-8B` | Dynamic GGUF (`8GB`, `q8_0` KV, `assistant-dense` imatrix) -> Quantized Verdict | 8 GB | 8 GB+ GPU, Apple Silicon, or CPU |
| [mac-apple-silicon-dwq.yaml](compress/mac-apple-silicon-dwq.yaml) | `Qwen/Qwen3-4B` | MLX `mixed_4_6` 4-bit DWQ -> Native MLX Verdict | 16 GB unified | Apple M1 / Apple M2 / Apple M3 / Apple M4 |
| [vllm-autoround-fp8.yaml](compress/vllm-autoround-fp8.yaml) | `Qwen/Qwen3-8B` | `llm-compressor` AutoRound `W4A16` -> vLLM Verdict | 16 GB | 16 to 24 GB+ CUDA GPU (vLLM serving) |
| [moe-specialist-24gb.yaml](compress/moe-specialist-24gb.yaml) | `allenai/OLMoE-1B-7B-0125-Instruct` | NF4 QLoRA + KL/A-GEM -> MoE Pruning (`64->48`) -> 4 GB Dynamic GGUF | 24 GB (+ 32 GB RAM) | 24 GB GPU (train) -> serves in 4 GB |
| [domain-specialist-tiny.yaml](compress/domain-specialist-tiny.yaml) | `Qwen/Qwen3-4B` | rsLoRA + KL/A-GEM -> `kl-surrogate` 4 GB GGUF + Rule-P Vocab Trim | 12 GB | 12 to 16 GB GPU -> serves in 4 GB |
| [long-context-12gb.yaml](compress/long-context-12gb.yaml) | `Qwen/Qwen3-8B` | 8K NF4 QLoRA -> 12 GB Dynamic GGUF (`32,768` ctx + `q8_0` KV) | 16 GB | 16 to 24 GB GPU -> serves 32K ctx in 12 GB |
| [moe-long-context-12gb.yaml](compress/moe-long-context-12gb.yaml) | `Qwen/Qwen3-30B-A3B` | REAP 25% MoE Pruning -> 12 GB Dynamic GGUF (`262K` ctx, `q4_0` KV, `cpu_moe: auto`) -> Long-Context Verdict | 12 GB (serve) / 24 GB+ (prune) | Linux CUDA GPU (prune) -> serves in 12 GB VRAM |
| [blackwell-nvfp4-qat.yaml](compress/blackwell-nvfp4-qat.yaml) | `Qwen/Qwen3-8B` | Native `NVFP4` QAT (`20`-step warmup) -> vLLM `NVFP4` (`fp8` KV) -> vLLM Verdict | 24 GB | NVIDIA Blackwell CUDA GPU (SM100+, Linux) |
| [convert-hybrid-gguf.yaml](compress/convert-hybrid-gguf.yaml) | `Qwen/Qwen3-1.7B` | Dense->Hybrid Conversion (4x smaller KV) -> Dynamic GGUF (`max_kld: 0.05`, `32K` ctx) -> Long-Context Verdict | 24 GB (convert) / 8 GB (serve) | Linux CUDA GPU (convert) -> serves on GPU, Mac, or CPU |
| [convert-hybrid-mlx.yaml](compress/convert-hybrid-mlx.yaml) | `Qwen/Qwen3-1.7B` | Dense->Hybrid Conversion (fixed interval) -> Native 4-Bit MLX Export -> Native MLX Verdict | 16 GB unified | Apple M1 / Apple M2 / Apple M3 / Apple M4 (CUDA recommended for full convert) |
| [vocab-trim-gemma4-gguf.yaml](compress/vocab-trim-gemma4-gguf.yaml) | `google/gemma-4-E2B-it` | Quantized GGUF + Multi-Format Vocab Trim (Rule-P/L/U + `llama-tokenize` parity) -> Quantized Verdict | 8 GB | 8 GB+ GPU, Apple Silicon, or CPU |

## Harness & Co-Optimization (`harness/`)

Container-based harness recipes screen task verifiers, split tasks into train/tune/held-out sets, and run inside an isolated offline Linux Docker 28+ relay sandbox (refused on macOS and Windows). `trace-to-tasks-synth.yaml`, `company-brain-safe-split.yaml`, `proxy-trace-repair.yaml`, `sleep-skillopt-offline.yaml`, and `mlx-harness-adapter-mac.yaml` run without Docker. Container recipes pin `harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa` (Apache-2.0, 904 tasks) with a bundled verifier-hygiene seed pack. See [docs/harness.md](../../docs/harness.md) and [docs/company-brain.md](../../docs/company-brain.md).

| Recipe | Model | Setup | Min VRAM | Highlights |
| --- | --- | --- | --- | --- |
| [company-brain-safe-split.yaml](harness/company-brain-safe-split.yaml) | n/a | Two-layer Company Brain split | n/a | macOS, Linux, or Windows (CPU); ingests ACL-tagged docs into SQLite retrieval and consolidates cleared `weight_eligible` procedures into skill cards and training rows |
| [company-brain-sdft-skald.yaml](harness/company-brain-sdft-skald.yaml) | `Qwen/Qwen3-4B` | Company Brain -> SDFT + SKALD | 24 GB | Linux CUDA (no Docker); chains cleared Company Brain rows and skill cards into Stage-1 SDFT with abstract skill-card teacher views |
| [trace-to-tasks-synth.yaml](harness/trace-to-tasks-synth.yaml) | n/a | Trace -> Harbor task synthesis | n/a | macOS, Linux, or Windows (CPU); converts Claude Code, Codex, Pi, OpenCode, or ATIF traces into verified Harbor task bundles (`repair`, `build`, `extend`) |
| [harness-only-gepa.yaml](harness/harness-only-gepa.yaml) | `Qwen/Qwen3-4B` | Harness only, GEPA | n/a | Linux + Docker 28+ + model server; rewrites Pi instructions, skills, tool rules, and compaction settings behind tuning and behavior checks |
| [harness-only-skillopt.yaml](harness/harness-only-skillopt.yaml) | `Qwen/Qwen3-4B` | Harness only, SkillOpt | n/a | Linux + Docker 28+ + model server; writes and refines Pi skill notes from task rollouts |
| [harness-adapter-local-1gpu.yaml](harness/harness-adapter-local-1gpu.yaml) | `Qwen/Qwen3-4B` | 1-GPU 4-bit adapter in Pi | 24 GB | Linux + Docker 28+; single GPU alternates between vLLM rollout serving (sleep mode) and LoRA training at 16k context |
| [harness-adapter-multi-2gpu.yaml](harness/harness-adapter-multi-2gpu.yaml) | `Qwen/Qwen3-4B` | 2-GPU adapters in Pi and OpenCode | 24 GB x 2 | Linux + Docker 28+; one GPU serves while the other trains; combines both adapters (`super_adapter`) and evaluates in both harnesses |
| [coopt-alternating.yaml](harness/coopt-alternating.yaml) | `Qwen/Qwen3-4B` | Alternating harness + model | 24 GB x 2 (or 48 GB x 1) | Linux + Docker 28+; alternates GEPA harness updates and adapter training alongside a matched-budget weights-only comparison arm |
| [proxy-trace-repair.yaml](harness/proxy-trace-repair.yaml) | `Qwen/Qwen3-4B` | Localized trace repair + SFT | 16 GB | Linux CUDA or Apple Silicon MLX; imports captured traces, strips secrets, rewrites failing assistant turns (zero prefix loss), and trains LoRA |
| [sleep-skillopt-offline.yaml](harness/sleep-skillopt-offline.yaml) | `Qwen/Qwen3-4B` | Offline SkillOpt-Sleep | n/a | Linux, macOS, or Windows (CPU/GPU, no Docker); clusters recurring failure signatures and proposes bounded skill updates behind leakage checks |
| [mlx-harness-adapter-mac.yaml](harness/mlx-harness-adapter-mac.yaml) | `Qwen/Qwen3-4B` | Native MLX harness GRPO | 16 GB unified | Apple M1 / Apple M2 / Apple M3 / Apple M4; non-container 4-bit affine LoRA GRPO with zero-copy base-reference KL |

## Model Merging, Refusal Removal & Quantized Export

Ready-to-edit `mergekit` configurations for `actuator merge` (`merge-slerp-qwen3-8b.yaml` and `merge-ties-llama3.1-8b.yaml`) live in [examples/merge/](../../examples/README.md#merge-configurations-examplesmerge). Export each LoRA run as merged weights first (`actuator export RUN --merged --out RUN/merged`), then run `actuator merge FILE --out DIR [--data my-eval.jsonl]`.

Refusal surgery and quantized export require no YAML file: `actuator abliterate MODEL --out DIR [--data FILE]` runs reversible directional surgery (`--mode refusal|overrefusal|topic`, with optional `--engine heretic`), and `actuator export RUN --gguf` (with `--quant`, `--imatrix`, `--ollama NAME`) or `actuator export RUN --vllm FP8_DYNAMIC` writes quantized weights. See [docs/export.md](../../docs/export.md).

## Customizing Any Recipe

Every recipe in this catalog is plain YAML. Change `transform.dataset` to a local `.jsonl`, `.csv`, `.parquet`, or Hugging Face dataset, adjust `budget` or `training.engine` (`actuator`, `unsloth`, `trl`, `mlx`), and preview before starting:

```bash
actuator run my-recipe.yaml --dry-run
```

See [docs/recipes.md](../../docs/recipes.md) for the full schema reference.

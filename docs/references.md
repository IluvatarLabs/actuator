# Research & Method References

Actuator implements published training, optimization, compression, surgery, and evaluation methods in clean-room code alongside integrations with open-source libraries. This page cites the primary research papers and public method references corresponding to capabilities shipped in Actuator.

For open-source software libraries integrated into Actuator, see the [Acknowledgements](../README.md#acknowledgements) and [THIRD-PARTY-NOTICES.md](../THIRD-PARTY-NOTICES.md).

## Training, Preference, Distillation & RL Algorithms

| Method / Capability | Actuator Surface | Reference |
| --- | --- | --- |
| **LoRA** | `lora:` / `actuator/adapters/trl/fastpath/lora.py` | Edward J. Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*, [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) |
| **QLoRA & NF4** | `quantization: nf4` / `actuator/adapters/trl/fastpath/nf4.py` | Tim Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs*, [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) |
| **DPO** | `transform.kind: dpo` / `actuator/adapters/trl/methods.py` | Rafael Rafailov et al. (2023), *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) |
| **IPO** | `loss_type: ipo`, `actuator/surgery/spellbreaker.py` | Mohammad Gheshlaghi Azar et al. (2023), *A General Theoretical Paradigm to Understand Learning from Human Preferences*, [arXiv:2310.12036](https://arxiv.org/abs/2310.12036) |
| **KTO** | `transform.kind: kto` / `actuator/adapters/trl/_methods_trainers.py` | Kawin Ethayarajh et al. (2024), *KTO: Model Alignment as Prospect Theoretic Optimization*, [arXiv:2402.01306](https://arxiv.org/abs/2402.01306) |
| **DPOP (DPO-Positive)** | `actuator/surgery/spellbreaker.py` | Arka Pal et al. (2024), *Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive*, [arXiv:2402.13228](https://arxiv.org/abs/2402.13228) |
| **ORPO** | `transform.kind: orpo` / `actuator/adapters/trl/_methods_trainers.py` | Jiwoo Hong et al. (2024), *ORPO: Monolithic Preference Optimization without Reference Model*, [arXiv:2403.07691](https://arxiv.org/abs/2403.07691) |
| **SimPO** | `transform.kind: simpo` / `actuator/adapters/trl/_methods_trainers.py` | Yu Meng et al. (2024), *SimPO: Simple Preference Optimization with a Reference-Free Reward*, [arXiv:2405.14734](https://arxiv.org/abs/2405.14734) |
| **PPO** | `loss_type: ppo` / `actuator/adapters/trl/_async_grpo_loss.py` | John Schulman et al. (2017), *Proximal Policy Optimization Algorithms*, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) |
| **GRPO** | `transform.kind: grpo` / `actuator/adapters/trl/async_grpo.py`, `sequential_grpo.py` | Zhihong Shao et al. (2024), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) |
| **DAPO** | `loss_type: dapo` / `actuator/adapters/trl/_async_grpo_loss.py` | Qiying Yu et al. (2025), *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) |
| **Dr. GRPO** | `loss_type: dr_grpo` / `actuator/adapters/trl/_async_grpo_loss.py` | Zichen Liu et al. (2025), *Understanding R1-Zero-Like Training: A Critical Perspective*, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) |
| **CISPO** | `loss_type: cispo` / `actuator/adapters/trl/_async_grpo_loss.py` | MiniMax et al. (2025), *Scaling Test-Time Compute Efficiently with Lightning Attention*, [arXiv:2506.13585](https://arxiv.org/abs/2506.13585) |
| **On-Policy Distillation (GKD / OPD)** | `transform.kind: distill` / `actuator/adapters/trl/distill.py` | Rishabh Agarwal et al. (2023), *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*, [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) |
| **SDFT (Self-Distillation Fine-Tuning)** | `transform.kind: self_distill` / `actuator/adapters/trl/self_distill.py` | Idan Shenfeld et al. (2026), *Self-Distillation Enables Continual Learning*, [arXiv:2601.19897](https://arxiv.org/abs/2601.19897) |
| **SDPO (Self-Distillation Policy Optimization)** | `transform.kind: sdpo` / `actuator/adapters/trl/distill.py` | Jonas Hübotter et al. (2026), *Reinforcement Learning via Self-Distillation*, [arXiv:2601.20802](https://arxiv.org/abs/2601.20802) |
| **MOPD & Uni-MOPD** | `transform.kind: mopd`, `uni_mopd_init_adapters` / `actuator/adapters/trl/distill.py` | Wenhan Ma et al. (2026), *MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training*, [arXiv:2606.30406](https://arxiv.org/abs/2606.30406); Wenzheng Chang et al. (2026), *Strong Starts, Simple Recipes: Unified Multi-Teacher On-Policy Distillation from Multimodal Specialists*, [arXiv:2611.34397](https://arxiv.org/abs/2611.34397) |
| **SKALD (Skill-Anchored Latent Distillation)** | `actuator/harness/skald.py`, `actuator/adapters/trl/_skald_hooks.py` | Yubo Jiang et al. (2026), *Distill Skills into Weights, Not Prompts: Abstract Skills as Privileged Signals for On-Policy Self-Distillation*, [arXiv:2608.09826](https://arxiv.org/abs/2608.09826) |
| **Context Cartridges** | `transform.kind: cartridge` (`mode: context`) / `actuator/adapters/specialist/cartridge.py` | Sabri Eyuboglu et al. (2025), *Cartridges: Lightweight and general-purpose long context representations via self-study*, [arXiv:2506.06266](https://arxiv.org/abs/2506.06266) |
| **CSPD (Composable Soft-Prompt Distillation)** | `mode: rl_expert` / `actuator/adapters/specialist/_cartridge_cspd.py`, `actuator/compress/soft_prompt.py` | Zhen Zhang et al. (2026), *Composable Soft-Prompt Distillation of RL Experts: Toward Continual Post-Training*, [arXiv:2611.27376](https://arxiv.org/abs/2611.27376) |
| **GRAFT (Gradient Routing)** | `actuator/adapters/trl/graft.py`, `_graft_train.py` | Jake Ward et al. (2026), *Gradient Routing Localizes and Removes Unintended Behaviors in RL*, [arXiv:2610.17062](https://arxiv.org/abs/2610.17062) |
| **Circuit Breakers (Representation Rerouting)** | `transform.kind: circuit_breaker` / `actuator/adapters/trl/circuit_breaker.py` | Andy Zou et al. (2024), *Improving Alignment and Robustness with Circuit Breakers*, [arXiv:2406.04313](https://arxiv.org/abs/2406.04313) |
| **A-GEM (Gradient Conflict Projection)** | `project_conflicts` / `actuator/control/preserve.py` | Arslan Chaudhry et al. (2018), *Efficient Lifelong Learning with A-GEM*, [arXiv:1812.00420](https://arxiv.org/abs/1812.00420) |
| **ZClip (Adaptive Spike Clipping)** | `actuator/control/safety.py` | Abhay Kumar et al. (2025), *ZClip: Adaptive Spike Mitigation for LLM Pre-Training*, [arXiv:2504.02507](https://arxiv.org/abs/2504.02507) |
| **Antidoom / FTPO (Doom-Loop Suppression)** | `actuator/adapters/trl/antidoom.py` | Liquid AI (2026), *Reducing Doom Loops with Final Token Preference Optimization* ([blog](https://www.liquid.ai/blog/antidoom), [code](https://github.com/Liquid4All/antidoom)) |
| **Sentence-BERT & Matryoshka Representation Learning** | `transform.kind: embed`, `rerank` / `actuator/adapters/embed/trainer.py` | Nils Reimers & Iryna Gurevych (2019), *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, [arXiv:1908.10084](https://arxiv.org/abs/1908.10084); Aditya Kusupati et al. (2022), *Matryoshka Representation Learning*, [arXiv:2205.13147](https://arxiv.org/abs/2205.13147) |

## Efficient Training, Optimizers & Kernels

| Method / Capability | Actuator Surface | Reference |
| --- | --- | --- |
| **FlashAttention & FlashAttention-2** | `fast_attention` / `actuator/adapters/trl/fastpath/attention.py` | Tri Dao et al. (2022), *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135); Tri Dao (2023), *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) |
| **RMSNorm** | `fused_norm` / `actuator/adapters/trl/fastpath/norm.py` | Biao Zhang & Rico Sennrich (2019), *Root Mean Square Layer Normalization*, [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) |
| **Liger Kernel** | `training.use_liger_kernel` (`[cuda]` extra) | Pin-Lun Hsu et al. (2024), *Liger Kernel: Efficient Triton Kernels for LLM Training*, [arXiv:2410.10989](https://arxiv.org/abs/2410.10989) |
| **Gated DeltaNet** | `actuator/adapters/trl/fastpath/deltanet.py`, `actuator/doors/convert/radlads.py` | Songlin Yang et al. (2024), *Gated Delta Networks: Improving Mamba2 with Delta Rule*, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) |
| **ActGRA & Shared-Weight Colocated RL** | `optim: actgra`, `vllm_weight_sharing` / `actuator/adapters/trl/fastpath/actgra.py`, `vllm_shared.py` | Stephen Chung et al. (2026), *PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090*, [arXiv:2611.37942](https://arxiv.org/abs/2611.37942) |
| **OCP Microscaling (MXFP4)** | `actuator/adapters/trl/fastpath/mxfp4.py` | Bita Darvish Rouhani et al. (2023), *Microscaling Data Formats for Deep Learning*, [arXiv:2310.10537](https://arxiv.org/abs/2310.10537) |
| **BitNet b1.58 (STE QAT)** | `ste-1.58`, `ste-2bit` / `actuator/adapters/trl/fastpath/ste_qat.py` | Shuming Ma et al. (2024), *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*, [arXiv:2402.17764](https://arxiv.org/abs/2402.17764) |
| **Compressed KV Cache (WRHT & Attention Sinks)** | `rollout_kv_cache` / `actuator/adapters/inference/kv_cache.py` | Guangxuan Xiao et al. (2023), *Efficient Streaming Language Models with Attention Sinks*, [arXiv:2309.17453](https://arxiv.org/abs/2309.17453); Amir Zandieh et al. (2025), *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*, [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) |
| **PagedAttention (vLLM)** | `use_vllm` (`[vllm]` / `[rl]` extra) | Woosuk Kwon et al. (2023), *Efficient Memory Management for Large Language Model Serving with PagedAttention*, [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) |

## Quantization, Compression, Merging & Architecture Conversion

| Method / Capability | Actuator Surface | Reference |
| --- | --- | --- |
| **GPTQ** | `actuator/adapters/llmcompressor/runner.py`, `actuator/actuators/_mlx_compress.py` | Elias Frantar et al. (2022), *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) |
| **SmoothQuant** | `actuator/adapters/llmcompressor/runner.py` | Guangxuan Xiao et al. (2022), *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*, [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) |
| **AWQ** | `actuator/adapters/llmcompressor/runner.py`, `actuator/actuators/_mlx_compress.py` | Ji Lin et al. (2023), *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*, [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) |
| **AutoRound** | `actuator/adapters/llmcompressor/runner.py` | Wenhua Cheng et al. (2023), *Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs*, [arXiv:2309.05516](https://arxiv.org/abs/2309.05516) |
| **QuIP & QuIP#** | `actuator/adapters/llmcompressor/runner.py` | Jerry Chee et al. (2023), *QuIP: 2-Bit Quantization of Large Language Models With Guarantees*, [arXiv:2307.13304](https://arxiv.org/abs/2307.13304); Albert Tseng et al. (2024), *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*, [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) |
| **SpinQuant** | `actuator compress rotate` / `actuator/adapters/llmcompressor/runner.py` | Zechun Liu et al. (2024), *SpinQuant: LLM quantization with learned rotations*, [arXiv:2405.16406](https://arxiv.org/abs/2405.16406) |
| **EoRA** | `actuator compress recover` / `actuator/compress/eora.py` | Shih-Yang Liu et al. (2024), *EoRA: Fine-tuning-free Compensation for Compressed LLM with Eigenspace Low-Rank Approximation*, [arXiv:2410.21271](https://arxiv.org/abs/2410.21271) |
| **Wanda** | `actuator compress slice-mlp` / `actuator/compress/moe_prune.py` | Mingjie Sun et al. (2023), *A Simple and Effective Pruning Approach for Large Language Models*, [arXiv:2306.11695](https://arxiv.org/abs/2306.11695) |
| **REAP (MoE Expert Pruning)** | `actuator compress prune` / `actuator/adapters/llmcompressor/runner.py` | Mike Lasby et al. (2025), *REAP the Experts: Why Pruning Prevails for One-Shot MoE compression*, [arXiv:2510.13999](https://arxiv.org/abs/2510.13999) |
| **AdaptiVocab** | `actuator/compress/vocab_adapt.py` | Itay Nakash et al. (2025), *AdaptiVocab: Enhancing LLM Efficiency in Focused Domains through Lightweight Vocabulary Adaptation*, [arXiv:2503.19693](https://arxiv.org/abs/2503.19693) |
| **RADLADS** | `actuator convert` / `actuator/doors/convert/radlads.py` | Daniel Goldstein et al. (2025), *RADLADS: Rapid Attention Distillation to Linear Attention Decoders at Scale*, [arXiv:2505.03005](https://arxiv.org/abs/2505.03005) |
| **Jet-Nemotron, GenDistill & Linearization Interface Repair** | `actuator convert` / `actuator/doors/convert/` | Yuxian Gu et al. (2025), *Jet-Nemotron: Efficient Language Model with Post Neural Architecture Search*, [arXiv:2508.15884](https://arxiv.org/abs/2508.15884); Juan Gabriel Kostelec et al. (2026), *When Perplexity Lies: Generation-Focused Distillation of Hybrid Sequence Models*, [arXiv:2603.26556](https://arxiv.org/abs/2603.26556); Ronglong Bao (2026), *Stuck on "A": Diagnosing and Repairing Interface Injury in Attention-to-KDA Linearization of a 0.6B Language Model*, [arXiv:2608.02689](https://arxiv.org/abs/2608.02689) |
| **Model Merging (TIES, DARE, MergeKit)** | `actuator merge` / `actuator/doors/mergekit.py` | Prateek Yadav et al. (2023), *TIES-Merging: Resolving Interference When Merging Models*, [arXiv:2306.01708](https://arxiv.org/abs/2306.01708); Le Yu et al. (2023), *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch*, [arXiv:2311.03099](https://arxiv.org/abs/2311.03099); Charles Goddard et al. (2024), *Arcee's MergeKit: A Toolkit for Merging Large Language Models*, [arXiv:2403.13257](https://arxiv.org/abs/2403.13257) |

## Surgery, Interpretability & Model Diff

| Method / Capability | Actuator Surface | Reference |
| --- | --- | --- |
| **Directional Refusal Ablation** | `actuator abliterate` / `actuator/surgery/directions.py`, `orthogonalize.py` | Andy Arditi et al. (2024), *Refusal in Language Models Is Mediated by a Single Direction*, [arXiv:2406.11717](https://arxiv.org/abs/2406.11717) |
| **Activation Steering & Representation Engineering** | `actuator steer`, `actuator diff` / `actuator/surgery/steer.py`, `actuator/diff/concepts.py` | Alexander Matt Turner et al. (2023), *Steering Language Models With Activation Engineering*, [arXiv:2308.10248](https://arxiv.org/abs/2308.10248); Andy Zou et al. (2023), *Representation Engineering: A Top-Down Approach to AI Transparency*, [arXiv:2310.01405](https://arxiv.org/abs/2310.01405) |
| **Spellbreaker** | `actuator/surgery/spellbreaker.py` | Ben Carman, *Spellbreaker* ([GitHub](https://github.com/benthecarman/spellbreaker), MIT License) |
| **LoRA Intruder Dimensions & Effective Rank** | `actuator diff` / `actuator/diff/layers.py` | Reece Shuttleworth et al. (2024), *LoRA vs Full Fine-tuning: An Illusion of Equivalence*, [arXiv:2410.21228](https://arxiv.org/abs/2410.21228); Olivier Roy & Martin Vetterli (2007), *The Effective Rank: A Measure of Effective Dimensionality*, EUSIPCO 2007 |

## Evaluation, Data Curation & Agentic Harnesses

| Method / Capability | Actuator Surface | Reference |
| --- | --- | --- |
| **Expected Validation Performance** | `actuator search` / `actuator/search/selection.py` | Jesse Dodge et al. (2019), *Show Your Work: Improved Reporting of Experimental Results*, [arXiv:1909.03004](https://arxiv.org/abs/1909.03004) |
| **Optuna** | `actuator search` / `actuator/search/driver.py` (`[search]` extra) | Takuya Akiba et al. (2019), *Optuna: A Next-generation Hyperparameter Optimization Framework*, [arXiv:1907.10902](https://arxiv.org/abs/1907.10902) |
| **Tulu 3 N-Gram Decontamination** | `actuator/data/rows/splitting.py` | Nathan Lambert et al. (2024), *Tulu 3: Pushing Frontiers in Open Language Model Post-Training*, [arXiv:2411.15124](https://arxiv.org/abs/2411.15124) |
| **GSM8K** | `actuator/probes/packs/gsm8k-mini/` | Karl Cobbe et al. (2021), *Training Verifiers to Solve Math Word Problems*, [arXiv:2110.14168](https://arxiv.org/abs/2110.14168) |
| **Safety & Over-Refusal Packs (XSTest, JailbreakBench, OR-Bench)** | `actuator/eval/safety/` | Paul Röttger et al. (2023), *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*, [arXiv:2308.01263](https://arxiv.org/abs/2308.01263); Patrick Chao et al. (2024), *JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models*, [arXiv:2404.01318](https://arxiv.org/abs/2404.01318); Justin Cui et al. (2024), *OR-Bench: An Over-Refusal Benchmark for Large Language Models*, [arXiv:2405.20947](https://arxiv.org/abs/2405.20947) |
| **GEPA** | `--harness-opt gepa` / `actuator/harness/refine.py` (`[optimize]` extra) | Lakshya A Agrawal et al. (2025), *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*, [arXiv:2507.19457](https://arxiv.org/abs/2507.19457) |
| **SkillOpt & SkillOpt-Sleep** | `--harness-opt skillopt` / `actuator/harness/refine.py`, `skillopt_sleep.py` (`[optimize]` extra) | Yifan Yang et al. (2026), *SkillOpt: Executive Strategy for Self-Evolving Agent Skills*, [arXiv:2605.23904](https://arxiv.org/abs/2605.23904) |
| **Localized Single-Turn Trace Repair** | `actuator/harness/trace_repair.py` | Zhou Yu et al. (2026), *Co-Evolving Harnesses and Models: On-Policy Correction Helps Weaker Models Catch Up Where Imitation Fails*, [arXiv:2609.09134](https://arxiv.org/abs/2609.09134) |

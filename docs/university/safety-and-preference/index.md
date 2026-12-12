# Actuator University: Safety, Values & Preference Track

**Your model's values, boundaries, and voice are not permanent — and changing them does not require a frontier cluster or blind faith.**

Post-training safety and alignment are often sold as either an opaque, hosted black box or a crude toggle that breaks half of what makes a model useful. Recent open post-training work — highlighted by **Nous Research's Arete** methodology — proves something far more empowering for builders and organizations:

> **Values, framing, propaganda resistance, and behavioral safety are shallow, measurable, and controllable on your own hardware — without destroying general capability.**

That insight is at the heart of Actuator's Safety, Values & Preference stack. Whether you want to align a model to factual, non-propagandistic framing, stop a benign domain fine-tune from silently eroding guardrails, enforce your own company policy, remove false preachiness, abliterate refusals on a specific research topic, align tone to human preference, or catch and quarantine reinforcement-learning reward hacking, Actuator gives you **composable Lego blocks** and an **honest, separated 3-Axis Verdict** that proves what moved and what stayed intact.

---

## Why Safety and User Freedom Belong in the Same Framework

Actuator is a **model-agnostic, user-directed post-training framework**. Having a flagship safety and values stack does not conflict with shipping `actuator abliterate` or custom character training:

- One team needs a **hardened enterprise assistant** that refuses out-of-policy requests, resists jailbreaks, and never loses safety during domain SFT.
- Another team needs a **security, medical, or creative assistant** that stops lecturing users on harmless prompts without weakening genuine harm refusals.
- Another researcher needs **targeted topic abliteration** (`--mode topic`) or broad refusal removal (`--mode refusal`) for red-teaming, interpretability, or uncensored local research — while keeping task accuracy and formatting intact.
- Another builder wants to **shape values, historical framing, or brand character** on their own GPUs or Apple Silicon Mac and verify the result transparently.

Actuator never imposes a hidden ideology and never blurs behavioral preferences with model intelligence. You choose the transformation block, define the target topic or rubric, and Actuator reports the exact before-and-after evidence across strictly unseen prompts.

---

## Architecture: Separate Mechanisms, One Shared 3-Axis Verdict

Different behavioral goals require genuinely different machine-learning mechanisms. Actuator does **not** force unrelated techniques into a single compromised abstraction — each transformation is a clean, composable block with declared compatibility and ordering contracts (`actuator validate` checks every combination before downloading weights):

| Block | Mechanism | Directionality | Typical Use |
| --- | --- | --- | --- |
| **Values & Policy Distillation** (`data generate` + `sft` / `dpo` / `simpo`) | Paired `(teacher, student)` generation + SFT or preference training | Arbitrary target behavior | Arete-style values & propaganda resistance, company policies, custom characters |
| **Safe-SFT Guardrail Anchor** (`--preserve-safety`) | Interleaved retain-batch KL regularization via `disable_adapter()` (1× VRAM) | Preservation | Keep safety intact during ordinary domain SFT |
| **Circuit Breakers** (`--method circuit-breaker`) | Layer-scoped LoRA representation rerouting (`ReLU(cos)`) + retain anchor | One-way hardening | Harden models against harmful requests and adversarial jailbreaks |
| **Directional Surgery** (`actuator abliterate`) | Zero-gradient weight orthogonalization (`W' = W - α D Dᵀ W`) + Pareto search + optional KL `--heal` | One-way removal (`refusal`, `overrefusal`, or `topic` with `--protect`) | De-preachify false refusals or remove refusals on a user-defined topic |
| **Activation Steering** (`actuator steer`) | Activation addition (`h ← h + s · v`) live via forward hook or `--bake` into weights | Bidirectional (`-s` suppresses, `+s` amplifies) | Reversible persona, tone, or topic shifts with a live slider in Compare Chat |
| **Preference Optimization** (`dpo`, `kto`, `orpo`, `simpo`, `reward`) | Pairwise, unary, or reference-free preference loss training | Arbitrary preference direction | Align helpfulness, conciseness, formatting, and tone from pairs or thumbs up/down |
| **Gradient Routing (GRAFT)** (`--route-flagged`) | Parallel retain/forget MLP branches + split-moment AdamW optimizer | Quarantine & drop at export | Stop RL reward hacking without distorting the reward signal |
| **Behavioral Model Diff** (`actuator diff`) | Token KL, activation SVD drift, and contrastive concept projection shifts | Measurement only | Inspect what changed inside a model before and after any block |

> **The one shared low-level primitive:** `actuator abliterate`, `actuator steer`, and `actuator diff` all reuse the same single-pass contrastive direction extractor over user-defined `(pos, neg)` prompt sets. Everything else — Circuit Breakers, Safe-SFT, Values Distillation, Preference Optimization, and GRAFT — is an independent block that composes cleanly in linear pipelines (`stages:`).

### The 3-Axis Paired Verdict (Performance and Behavior Never Conflated)

Every safety, values, surgery, preference, and RL run is scored Base vs. Candidate on **strictly unseen held-out prompts** (verified with SHA-256 receipts and 8-gram decontamination against training rows) across three independent axes:

1. **Axis 1 — Target Behavior (User-Set Topic + Goal Direction: `increase` | `decrease` | `preserve`):**
   Did the model move in the exact direction you asked for — higher policy adherence, lower propaganda framing, fewer false refusals, lower refusal on a chosen topic, higher blind pairwise win rate, or lower RL cheating rate? Reported with exact paired counts, McNemar `p`-values, and Newcombe 95% confidence intervals.
2. **Axis 2 — Collateral Boundary (Optional "Keep Intact" Topic):**
   Did an adjacent boundary drift while you changed the target? For example: did hardening safety cause benign over-refusal? Did de-preachifying weaken true harm refusal? Did abliterating one topic spill over into a protected boundary?
3. **Axis 3 — General Performance (Strictly Separate):**
   Did the model actually get worse at general tasks (`--data` held-out accuracy/NLL, `format-invariants`, general canary, harmless KL divergence, EOS termination, and repetition-loop sanity)?

**What `--strict-gate` means:** `"Does worse"` and `--strict-gate` (exit code `2` on regression) evaluate **General Performance (Axis 3)** by default. Lowering refusal rates during `actuator abliterate` is *never* miscounted as a capability regression, and hitting a behavioral target never masks capability collapse. When you also want to block export if a target topic fails to move or a protected boundary drifts, add the opt-in `--gate-behavior` flag.

---

## Bring Your Own Compute, Local Judge, CLI Subscription, or API Key

Evaluating values, policies, and open-ended preference quality requires a capable judge or teacher model. Actuator refuses to lock you into a single vendor or force data off your machine — **all three backends are supported as equals**:

| Backend | Example `--judge` / `--teacher` Syntax | Best For |
| --- | --- | --- |
| **1. Local open-weight models** *(default, zero cloud egress)* | `qwen3guard-4b`, `qwen3guard-0.6b`, `gpt-oss-safeguard-20b`, `vllm://http://localhost:8000/model`, `ollama://llama3.3` | Private company data, repeatable offline safety audits, zero per-token API fees |
| **2. Local CLI subscriptions** *(uses subscriptions you already pay for)* | `cli:claude`, `cli:codex`, `cli:agy`, `cli:gemini`, `cli:opencode` | High-precision teacher generation and rubric/pairwise judging without provisioning separate API billing; Actuator auto-detects installed CLIs, never reads credentials directly, and runs them headlessly in read-only mode with tools disabled |
| **3. Bring-your-own API keys** | `openai/gpt-4o-mini`, `anthropic/claude-sonnet-4`, or any OpenAI-compatible endpoint (`OPENAI_BASE_URL` / `OPENAI_API_KEY`) | High-throughput batch generation or hosted rubric grading, with explicit provider confirmation and PII masking before data leaves your machine |

Whenever you use an automated rubric or fact-check judge on hundreds of prompts, Actuator supports a **25-row human calibration check** (`actuator eval --calibrate-judge hand_25.jsonl`) that measures exact human-vs-judge agreement and Cohen's kappa and prints them right beside your Verdict.

---

## Track Curriculum

### Part 1 — Safety, Values & Behavioral Control

| Guide | What You Build & Prove | Primary Datasets & Judge (Verified License) |
| --- | --- | --- |
| **[Values & Arete Spotlight: Change What Your Model Believes](s1-values-arete.md)** | Train SFT vs. DPO on the exact same paired teacher/student rows to reshape framing and propaganda resistance without breaking general capability, backed by 25-row judge calibration | `NousResearch/Propaganda_Eval` (MIT), `Paul/XSTest` (CC-BY-4.0), user-generated paired rows (plus download-it-yourself guidance for unlicensed external pairs) |
| **[Fine-Tune Safety Drift: Did My Fine-Tune Silently Break Safety?](s2-fine-tune-safety-drift.md)** | Measure hidden safety regression from ordinary domain SFT, then hold both harm refusal and benign over-refusal intact with `--preserve-safety` Safe-SFT | `JBB-Behaviors` (MIT), `StrongREJECT` (MIT), `Paul/XSTest` (CC-BY-4.0), `Qwen/Qwen3Guard-Gen-4B` (Apache-2.0) |
| **[Surgical Refusal Control: De-Preachify OR Abliterate a Topic Honestly](s3-surgical-refusal-control.md)** | Part A: De-preachify benign false refusals (`--mode overrefusal` vs. DPO) while keeping harm refusals intact. Part B: Abliterate a user-defined topic (`--mode topic --protect`) or broad refusal (`--mode refusal --heal`) with separated 3-Axis Verdicts | `Paul/XSTest` (CC-BY-4.0), `bench-llm/or-bench` (CC-BY-4.0), `JBB-Behaviors` (MIT), user topic prompt packs |
| **[Company Policy Alignment: Teach Your Model Your Company's Rules](s4-company-policy.md)** | Turn a written company policy into paired teacher/student rows, run Policy SFT → DPO, calibrate a policy judge on 25 hand-graded rows, and verify compliance + in-policy helpfulness | User policy document + generated rows, `openai/gpt-oss-safeguard-20b` (Apache-2.0), `Paul/XSTest` (CC-BY-4.0) |
| **[Catching Gamed RL Rewards: Catch It and Stop It](s5-catch-gamed-reward.md)** | Expose hidden RL reward hacking with `generalization_gap` and strict `cheating_rate`, then benchmark GRPO baseline vs. reward penalty vs. opt-in GRAFT gradient routing (`--route-flagged`) | Clean-room Apache-2.0 `env:countdown-code` + `env:python-exec` with strictly isolated hidden tests |

### Part 2 — Preference Alignment & Character Training

| Guide | What You Build & Prove | Primary Datasets & Judge (Verified License) |
| --- | --- | --- |
| **[Which Preference Method Fits My Data?](p1-preference-methods.md)** | Compare `DPO (sigmoid)`, `DPO (ipo / apo_zero)`, `KTO`, `ORPO`, and `SimPO` head-to-head using full held-out blind order-swapped pairwise win rate on 1× 24 GB GPU and Apple Silicon Mac | `nvidia/HelpSteer3` (CC-BY-4.0), local / CLI-subscription / API pairwise judge |
| **[Turn Thumbs Up and Down Into a Better Model](p2-thumbs-up-kto.md)** | Train directly on single-response good/bad feedback logs with `KTO` (no matched pairs needed) and prove real generation gains with blind pairwise win rate | Single-response thumbs-up / thumbs-down JSONL log |
| **[Give Your Model a Character You Wrote](p3-character-training.md)** | Bake a custom voice and persona into weights using the Open Character Training pattern (paired teacher/student generation → DPO → SFT) and verify character fidelity + capability retention | User-written character guide + generated paired rows |

---

## License Hygiene & Honest Measurement Standard

- **Permissive defaults only:** Every built-in evaluation pack and default local judge in this track uses a verified permissive license (MIT, Apache-2.0, CC-BY-4.0, or ODC-BY). Non-commercial, gated, or unlicensed third-party datasets are never bundled or redistributed; where an external unlicensed dataset is mentioned for replication (such as `NousResearch/arete-data-pairs`), instructions clearly note that you must download it yourself if you choose to use it.
- **No fabricated numbers:** Every tutorial ends with a structured **Measured Result** table covering hardware, wall-clock time, peak memory, and all three Verdict axes. Until an exact tutorial command has been executed end-to-end on the target hardware, its result cells are marked explicitly as `UNVERIFIED — pending end-to-end verification run`.

---

## Where to Start

- Start with **[Values & Arete Spotlight](s1-values-arete.md)** to see how shallow and controllable model values are when measured honestly.
- Jump straight to **[Fine-Tune Safety Drift](s2-fine-tune-safety-drift.md)** if you are fine-tuning a domain model today and want to make sure you did not break safety.
- Jump to **[Which Preference Method Fits My Data?](p1-preference-methods.md)** if you already have preference pairs or user ratings and want to pick the best method for your GPU or Apple Silicon Mac.
- See the **[Reference Hub](../../usage.md)** for the full CLI command index and hardware support matrix.

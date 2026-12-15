# Catastrophic Forgetting Study (`Qwen/Qwen2.5-7B-Instruct` LoRA SFT)

Fine-tuning `Qwen/Qwen2.5-7B-Instruct` on `Alpaca` (64 steps, default LoRA SFT at `lr=2e-4`) strongly improves held-out Alpaca-256 NLL (`1.2424 → 1.0602`) but drops full **541-prompt `lm-eval 0.4.13` `ifeval`** accuracy by **-12.63 percentage points** (`71.72% → 59.09%`, pooled exact McNemar `p = 1.98e-30`).

## 1. 3-Seed Triton Fused KL Pareto Study (12 Runs, `n = 1,623` Pooled `ifeval`)

Using Actuator's chunked **Triton Fused CE+KL** kernel (`--preserve-kl`) and damped **Adaptive KL** (`--adaptive-kl`) across **3 seeds (`0, 1, 2` × 4 arms)** on RTX PRO 6000 (with independent 24 GB RTX 3090 VRAM verification confirming `15,876 MiB` vs `15,876 MiB`, `+0.0 MiB` overhead):

| Configuration | Setting | Alpaca-256 NLL (Mean ± SD) | 541-Prompt `ifeval` (Mean ± SD) | Pooled vs. Untouched (`p`) | Peak VRAM (Fused KL) | Pareto-Optimal? |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **Untouched Base** | *(none)* | 1.2424 | **71.72%** (388/541) | baseline | — | — |
| **Uncontrolled SFT** | 64 steps, `lr=2e-4` | **1.0602 ± 0.0018** | 59.09% ± 1.30% | -12.63 pp (`1.98e-30`) | 19.1 GiB (off) | Yes (max adapt) |
| **Plain Lower LR** | 64 steps, `lr=5e-5` | **1.0827 ± 0.0012** | 70.61% ± 0.98% | -1.11 pp (`0.234`) | 19.1 GiB (off) | **Yes** |
| **Static Triton Fused KL** | `--preserve-kl 2.0` | 1.1502 ± 0.0051 | **71.41% ± 0.53%** | **-0.31 pp (`0.756`)** | **19.1 GiB (`+0 MiB`)** | **Yes (best retention)** |
| **Damped Adaptive Fused KL** | `--preserve-kl 0.2 --adaptive-kl 0.05` | 1.1569 ± 0.0146 | 69.99% ± 0.56% | -1.73 pp (`0.056`) | 19.1 GiB (`+0 MiB`) | No (dominated) |

**Key findings:**

1. **Zero VRAM overhead for KL preservation:** Triton Fused CE+KL eliminates the `+5.1 GiB` memory overhead of earlier eager KL (`19,515 MiB` vs `19,553 MiB` uncontrolled on RTX PRO 6000; `15,876 MiB` vs `15,876 MiB` on 24 GB RTX 3090; 100% fused microbatches, zero eager fallback).
2. **Clear two-lever Pareto frontier:** **Plain Lower LR (`5e-5`)** gives the strongest task adaptation (`1.0827` NLL) while holding `ifeval` at `70.61%` (`+11.52 pp` over uncontrolled, `p = 3.89e-27`). **Static Triton Fused KL (`--preserve-kl 2.0`)** sits at the maximum-retention end of the frontier (`71.41%` vs `71.72%` untouched, matching untouched `388/541` on 2 of 3 seeds; `+12.32 pp` over uncontrolled, `p = 8.06e-31`), trading `+0.0675` Alpaca NLL for near-zero forgetting at zero extra VRAM.
3. **Adaptive KL does not beat static KL or lower LR here:** Damped Adaptive KL (`--preserve-kl 0.2 --adaptive-kl 0.05`) strongly curbs forgetting versus uncontrolled SFT (`p = 4.84e-26`), but remains Pareto-dominated by both Plain Lower LR (`5e-5`) and Static Triton Fused KL (`2.0`) on short 64-step SFT. Start with a lower learning rate when you want stronger adaptation, or `--preserve-kl` when strict general-capability retention matters most.

---

## 2. Historical `v0.2.2` Eager-KL Baseline (2 Seeds, 12 Runs on RTX 3090 24 GB)

Before Triton Fused CE+KL and damped step-mean updates landed, eager KL added `+5.1 GiB` VRAM and unsmoothed single-micro-batch adaptive steering (`ema_alpha=1.0`, `factor=1.5`) overshot mid-run:

| Configuration | Setting | Alpaca-256 NLL (Mean ± SD) | 541-Prompt `ifeval` (Mean ± SD) | Pooled vs. Uncontrolled (`p`) | Peak VRAM |
| --- | --- | ---: | ---: | --- | ---: |
| **Untouched Base** | *(none)* | 1.2428 | **73.38%** (397/541) | baseline | — |
| **Uncontrolled SFT** | 64 steps, `lr=2e-4` | **0.9690 ± 0.0001** | 64.42% ± 1.44% | -8.96 pp vs. base (`1.25e-13`) | 15.5 GiB |
| **Lower LR (Plain)** | 64 steps, `lr=5e-5` | **0.9866 ± 0.0010** | **71.26% ± 0.39%** | **+74 hits (`5.86e-8`) — Pareto best** | **15.5 GiB** |
| **Fewer Steps (Plain)** | 24 steps, `lr=2e-4` | 0.9817 ± 0.0010 | 69.41% ± 0.91% | +54 hits (`1.07e-5`) | 15.5 GiB |
| **Static KL (Eager)** | `--preserve-kl 2.0` | 1.0519 ± 0.0057 | 69.87% ± 0.00% | +59 hits (`8.57e-6`) | 20.6 GiB |
| **Balanced Adaptive KL (Eager)** | `--preserve-kl 0.1 --adaptive-kl 0.15` | 0.9734 ± 0.0014 | 65.53% ± 1.70% | +12 hits (`0.261`, not sig.) | 20.6 GiB |
| **Tight Adaptive KL (Eager)** | `--preserve-kl 0.2 --adaptive-kl 0.05` | 1.0327 ± 0.0124 | **71.07% ± 0.13%** | **+72 hits (`1.76e-8`)** | 20.6 GiB |

For release history and full benchmark details, see [CHANGELOG.md](../CHANGELOG.md). For optional control flags and YAML syntax, see [Recipes & YAML Configs](recipes.md#7-optional-ml-native-closed-loop-control).

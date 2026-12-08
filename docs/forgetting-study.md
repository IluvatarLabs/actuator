# Catastrophic Forgetting Study (`Qwen/Qwen2.5-7B-Instruct` LoRA SFT, 2 Seeds)

Fine-tuning `Qwen/Qwen2.5-7B-Instruct` on `Alpaca` (64 steps, default LoRA SFT at `lr=2e-4`) improves held-out Alpaca-256 NLL (`1.2428 → 0.9690`) but drops full **541-prompt `lm-eval 0.4.13` `ifeval`** accuracy by **-8.96 points** (`0.7338 → 0.6442`, pooled McNemar `p = 1.25e-13`). We compared Actuator's optional live-batch **Adaptive KL** head-to-head against plain hyperparameter baselines across **2 seeds (12 runs on RTX 3090 24 GB)**:

| Configuration | Setting | Alpaca-256 NLL (Mean ± SD) | 541-Prompt `ifeval` (Mean ± SD) | Pooled vs. Uncontrolled (`p`) | Peak VRAM |
| --- | --- | ---: | ---: | --- | ---: |
| **Untouched Base** | *(none)* | 1.2428 | **0.7338** (397/541) | baseline | — |
| **Uncontrolled SFT** | 64 steps, `lr=2e-4` | **0.9690 ± 0.0001** | 0.6442 ± 0.0144 | -8.96 pts vs. base (`1.25e-13`) | 15.5 GiB |
| **Lower LR (Plain)** | 64 steps, `lr=5e-5` | **0.9866 ± 0.0010** | **0.7126 ± 0.0039** | **+74 hits (`5.86e-8`) — Pareto best** | **15.5 GiB** |
| **Fewer Steps (Plain)** | 24 steps, `lr=2e-4` | 0.9817 ± 0.0010 | 0.6941 ± 0.0091 | +54 hits (`1.07e-5`) | 15.5 GiB |
| **Static KL (Plain)** | `--preserve-kl 2.0` | 1.0519 ± 0.0057 | 0.6987 ± 0.0000 | +59 hits (`8.57e-6`) | 20.6 GiB |
| **Balanced Adaptive KL** | `--preserve-kl 0.1 --adaptive-kl 0.15` | 0.9734 ± 0.0014 | 0.6553 ± 0.0170 | +12 hits (`0.261`, not sig.) | 20.6 GiB |
| **Tight Adaptive KL** | `--preserve-kl 0.2 --adaptive-kl 0.05` | 1.0327 ± 0.0124 | **0.7107 ± 0.0013** | **+72 hits (`1.76e-8`)** | 20.6 GiB |

**Honest takeaway:** Tight Adaptive KL reliably prevents forgetting versus default `lr=2e-4` (`p = 1.76e-8`) and outperforms strong static KL (`2.0`) on both axes, **but plain lower LR (`5e-5`) strictly dominates Tight Adaptive KL on short 64-step SFT** (matching `ifeval` at `p = 0.916` with significantly better Alpaca NLL, `-5.1 GiB` VRAM, and `32%` faster training), and Balanced Adaptive KL (which had slightly lower Alpaca NLL at `0.9734`) was not significant on `ifeval` across 2 seeds. Per-step telemetry traced the gap to unsmoothed single-micro-batch KL steering (`ema_alpha=1.0`, `factor=1.5`) causing mid-run KL weight overshoots; fixing step-mean EMA smoothing and chunked KL is a `v0.3` engineering target.

For release history and full benchmark details, see [CHANGELOG.md](../CHANGELOG.md). For optional control flags and YAML syntax, see [Recipes & YAML Configs](recipes.md#7-optional-ml-native-closed-loop-control).

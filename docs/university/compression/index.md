# Track 4: Shrink & Certify (Modular Compression)

*Actuator University · [Back to University Hub](../index.md)*

Three hands-on guides showing how to fit 4B–30B models onto 4–12 GB GPUs, Apple Silicon Macs, or Blackwell servers — and **prove** with Actuator's Cross-Runtime Quantized Verdict that compression did not silently break tool calls, long-context recall, or clean endings.

Every block in this track runs directly on Actuator today, validates hardware and ordering contracts before loading weights (`actuator validate`), and compares compressed artifacts sequentially against their 16-bit reference so both models never coexist in VRAM or unified RAM.

---

## Curriculum

| # | Tutorial | Outcome You Build & Prove | Primary Commands & Recipes |
| --- | --- | --- | --- |
| 1 | [Shrink Without Breaking Tool Calling](c1-dynamic-gguf-tool-calling.md) | Why Top-1 accuracy hides tool-call collapse; chat-calibrated Dynamic GGUF (`assistant-dense`) + `divergence_at_32` + loop sanity + Optuna `compress search` | `compress/local-agent-8gb`, `actuator compress search`, `--eval quantized,long-context,agent-env` |
| 2 | [Apple Silicon MLX DWQ & Memory Diagnostics](c2-apple-silicon-mlx-dwq.md) | Disk-cached MLX `mixed_4_6` DWQ compression + Native MLX Quantized Verdict + diagnosing macOS wired-memory throughput cliffs | `compress/mac-apple-silicon-dwq`, `actuator export --mlx` |
| 3 | [Prune + Recover vs. Train Smaller](c3-prune-recover-vs-train-smaller.md) | REAP / pure-GGUF MoE pruning + EoRA / LoRA recovery `PipelineRecipe` vs. starting from a smaller model, plus Blackwell `NVFP4`/FP8 notes | `compress/moe-long-context-12gb`, `actuator compress prune`, `actuator compress recover` |

---

## The "Shrink & Certify" Rule

Never ship a quantized or pruned checkpoint on perplexity or Top-1 accuracy alone. Always check:

1. **Token-distribution fidelity:** `kld_mean ± kld_stderr` and `top_token_agreement` against the exact 16-bit reference on strictly disjoint held-out data.
2. **Multi-token rollout stability:** `divergence_at_32` plus greedy EOS, repetition-loop, and tool-leak sanity checks.
3. **Deployment-matched workload checks:** KV-cache-matched long-context passkey recall (`--eval quantized,long-context`) and paired agent/schema accuracy (`--eval quantized,agent-env`) under the exact `--kv-quant` and `--context` you plan to serve.

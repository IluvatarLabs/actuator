# Actuator Reference (Coding Agents)

Model-agnostic post-training framework for SFT, Vision SFT, DPO, KTO, ORPO, GRPO/RL,
distillation, merging, and refusal removal with paired before/after Verdict.

@commands@

## Exit Codes

- `0` — Success (training completed; with `--strict-gate`, Verdict passed).
- `2` — Refused (invalid inputs/recipe) or blocked by `--strict-gate` / failed integrity check.
- `3` — Internal crash (traceback printed; verdict is unknown).
- `4` — Completed with indeterminate verdict (search).

## Data Curation & Vibe Post-Training (`--json`)

`actuator data plan | preview | build concept.yaml` turns a concept into a dataset: a zero-token plan, a small sample, then `heldout.jsonl` first (disjoint seeds) and `train.jsonl` with a SHA-256 `manifest.json`.
`actuator data distill-prompt` turns a system prompt into weights: replies are written with it, and trained on without it.
`actuator data traces LOGS --out FILE` imports passing agent logs and redacts secrets/PII by default.

- Teacher & judge providers (all accept `--mask-pii` to redact secrets/PII before egress):
  - Local servers: `ollama/<model>`, `vllm/<model>`, `vllm://http://host:port/model`, `local:<model>`.
  - Local subscription CLIs: `cli:claude` (zero-tool isolated), `cli:codex`, `cli:agy`, `cli:gemini`, `cli:opencode`.
  - BYO API keys: `openai/<model>`, `anthropic/<model>`, `openrouter/<model>`.

## RL Environments & Rewards (prompt-only rows or an environment as `DATA`)

`--goal auto` (the default) trains GRPO on prompt rows without a completion and on environments;
`--goal` takes `auto`, `sft`, `preference`, `distill`, `self-distill` (aliases `sdft`, `opsd`), `reward`, `embed`, or `rerank`, and has no `grpo` choice.

- Built-in zero-config environments (`env:`):
  `env:math-verify`, `env:python-exec`, `env:json-schema`, `env:tool-call`, `env:sql-exec`, `env:format-follow`.
- External environments:
  - `vf:<name>`: Prime Intellect `verifiers`-compatible single/multi-turn environments.
  - `harbor:<dataset>`: Docker-sandboxed Harbor coding-agent task sets (`@harbor@`).
  - `openenv:<url|hf-space|docker://image>`: OpenEnv protocol WebSocket/HTTP/MCP/Docker environments (`@openenv@`).
- Rewards (`--reward`, composable via `name1=0.7,name2=0.3`):
  - `env:<name>` (built-in deterministic RL environment verifiers)
  - `trl:accuracy_reward` (`math-verify`), `format-invariants`
  - `judge:<model>` (async OpenAI-compatible LLM-as-a-judge; reads `OPENAI_BASE_URL` / `OPENAI_API_KEY`)
  - `FILE.py:FUNCTION` (custom Python reward callable)

## Clean YAML Recipe Schema

```yaml
run: {id: my-run, seed: 42}
model: Qwen/Qwen3-4B
quantization: nf4                  # omit for bf16 LoRA; affine4 on Apple Silicon MLX
lora: {r: 16, alpha: 16, dropout: 0.0, targets: all-linear}
transform:
  kind: sft                        # sft | dpo | kto | orpo | grpo | distill | self_distill | reward
  dataset: my-data.jsonl           # local JSONL/JSON/CSV/Parquet/TXT or HF dataset ID
  # environment: env:python-exec   # or vf:<env> / harbor:<dataset> / openenv:<url> for agentic RL
  # teacher_model_kind: ema        # ema (default) | base | live (for self_distill)
  # rubric_mode: veto              # veto | score (for GRPO with reward_combinator)
  # reward_normalization: per_reward # group | batch | none | per_reward
pre_flight: null                   # optional: {check_env, filter_pass_rate, filter_samples, allow_high_lr}
                                   #   before training: check_env: true refuses an environment that can
                                   #   be gamed or is broken; filter_pass_rate: [0.1, 0.9] (GRPO) keeps the prompts the model
                                   #   solves 10-90% of filter_samples: 8 tries; allow_high_lr: true skips the LR check
budget: {epochs: 1}                # or {steps: 500}
training:
  engine: actuator                 # actuator | unsloth | trl | mlx
  learning_rate: 2e-4              # DPO default: 1e-5; full-finetuning: 2e-5
  max_length: 2048
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 4
  save_steps: 50                   # rolling checkpoints ON by default: every 50 steps, or a quarter of a run under 200 steps; 0 turns them off
  save_total_limit: 2              # default: the 2 latest checkpoints kept
eval:
  mode: fast                       # fast | strict | none
  strict_gate: false               # true: nothing is exported unless it passes
  canary: false
  judge: null                      # or "openai/gpt-4o-mini"
export: {format: adapter}          # adapter | merged | lora-gguf | bundle, and gguf beside it
control: null                      # optional: {safety, preserve, adaptive_kl}
trainer_args: {}                   # direct HF/TRL Trainer kwargs escape hatch
lora_args: {}                      # direct PEFT LoraConfig kwargs escape hatch
model_args: {}                     # direct from_pretrained kwargs escape hatch
engine_args: {}                    # direct fastpath toggles (fused_lora, fast_attention, fused_norm, fused_loss, compile_layers)
# Long-context MoE toggles on training: experts_in_4bit, moe_chunk_size, ple_cpu_offload
report: runs/my-run/
```

## Python SDK (Lazy, Zero-Torch on `import actuator`)

```python
import actuator
from actuator import ControlConfig, attach_control

run = actuator.train(
    data="my-data.jsonl",
    model="Qwen/Qwen3-4B",
    preset="balanced",
    eval_mode="fast",  # "fast" | "strict" | "judge:<model>" | "none"
    export_mode="adapter",  # "adapter" | "merged"
    preserve_kl=0.05,  # or control=ControlConfig(...)
    out="runs/my-run",
)
print(run.verdict.status, run.verdict.summary, run.chat("Hello"))
run.export(gguf="q4_k_m", imatrix=True, ollama="my-bot", out="runs/my-run-gguf")
actuator.run("recipes/catalog/sft/qwen3-4b-qlora.yaml", overwrite=True)
actuator.evaluate("runs/my-run/export-adapter", data="held.jsonl", against="Qwen/Qwen3-4B")

# Closed-loop control on a TRL trainer of your own:
attach_control(trainer, ControlConfig.from_dict({"safety": {}, "preserve": {"kl_coef": 0.05}}))
```

## Local HTTP + SSE API (`actuator serve`)

- `POST /v0/train/preview` — In-process recipe & memory-fit preview.
- `POST /v0/validate` — In-process YAML recipe validation.
- `POST /v0/uploads` — Binary multipart upload (JSONL, CSV, Parquet, PDF, DOCX, images).
- `POST /v0/jobs` / `GET /v0/jobs/{id}/stream` / `GET /v0/events` — Isolated GPU jobs + SSE streaming.
- `GET /v0/jobs/{id}/explain` — Structured Verdict and receipt JSON.
- `POST /v0/chat/stream` / `POST /v0/chat/compare/stream` — Streaming chat and warm adapter-toggled Compare Chat.
- `GET /v0/doctor` / `POST /v0/addons/{name}/install` — Hardware fit and 1-click extras installer.

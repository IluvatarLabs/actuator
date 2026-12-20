"""``actuator agent-docs`` — concise, deterministic reference for coding agents.

Stdlib-only and zero-torch: emits a token-efficient summary of Actuator's CLI verbs,
training flags, YAML recipe schema, Python SDK, RL environments, and ML-native
control toggles so coding agents can drive Actuator accurately without scanning the tree.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

__all__ = ["COMMAND", "HELP", "add_arguments", "agent_docs_data", "render_agent_docs", "run"]

COMMAND = "agent-docs"
HELP = "print a compact CLI, YAML recipe, RL, and Python SDK reference for coding agents"

_DOCS_MARKDOWN = """\
# Actuator Reference (Coding Agents)

Model-agnostic post-training framework for SFT, Vision SFT, DPO, KTO, ORPO, GRPO/RL,
distillation, merging, and refusal removal with paired before/after Verdict.

## Primary CLI Commands (10 Verbs)

- `actuator ui [--host 127.0.0.1 --port 8765]` — Launch FastAPI + SSE server and open Web UI.
- `actuator train DATA [flags]` — Auto-fit hardware, build recipe, train, and compute Verdict.
- `actuator run RECIPE.yaml [flags]` — Run a YAML recipe end-to-end (`--dry-run` is read-only).
- `actuator chat MODEL [--compare [BASE]] [--image FILE] [--thinking|--no-thinking] [--memory PATH] [--memory-window N] [--kv-cache int4|int3] [--json]`
- `actuator export MODEL --out DIR (--gguf [--quant q4_k_m] [--imatrix] [--target-vram SIZE | --max-kld FLOAT | --allocation MASK.json] [--alloc-mode {imatrix,kl-surrogate}] [--calibration-mode {full,assistant-dense,assistant-masked,assistant-only}] [--calibration-mix FLOAT] [--context INT] [--kv-quant {f16,q8_0,q4_0}] [--prune-experts K] [--trim-vocab VAL] [--allow-unverified] [--allow-custom-runtime] [--ollama NAME [--replace]] | --merged | --vllm SCHEME | --mlx [--q-bits 4|8] | --torchao [SCHEME] | --adapter)`
- `actuator eval MODEL --eval SPEC [--data FILE] [--against BASE --out DIR] [--strict-gate]`
- `actuator push ARTIFACT --repo OWNER/NAME [--public] [--export-anyway]`
- `actuator merge CONFIG.yml --out DIR [--data FILE]`
- `actuator recipes [list [--category CAT] | fetch ID [--out FILE]]`
- `actuator doctor [--json]` — Inspect GPUs, VRAM, installed extras, and model fit.

## More Commands

- `actuator abliterate MODEL --out DIR [--data FILE]` — Directional refusal removal with Verdict.
- `actuator compress {rotate|prune|prune-gguf|slice-mlp|trim-vocab|recover|draft-head|search} MODEL --out PATH [flags]` — Weight rotation (SpinQuant), REAP MoE pruning (16-bit HF), pure-GGUF structural compression (`prune-gguf --experts K`, `slice-mlp --width W`, `trim-vocab --vocab K|auto`), EoRA recovery (`recover`), EAGLE-3/MTP draft heads (`draft-head`), and Pareto quant search (`search`).
- `actuator convert MODEL --out DIR [--preset standard|thorough] [--data FILE] [--dry-run]` — Rebuild a dense model with linear-attention layers (a 4x smaller conversation cache), then check its chat, long-text recall and Verdict; nothing is exported unless every check passes.
- `actuator data {validate|split|generate|filter|plan|preview|build|distill-prompt|traces|push|search}` — Schema/quality validation, deduplication, document Q&A, RL prompt pass-rate filtering (`actuator data filter --min-pass 0.1 --max-pass 0.9 --env ENV`), concept-to-dataset (`plan -> preview -> build`), prompt distillation, agent trace import, and Hub dataset push/search (`--json` supported).
- `actuator env check ENV [--data FILE] [--eval-data FILE] [--probes|--no-probes] [--max-tasks 8] [--json]` — Checks that the environment scores correct answers in full, gives nothing for empty or cheating answers, and (with both files) that no held-back row copies a training row; `--data` rows are the tasks checked. Prints Passed / Partly checked (exit `0`) or Can be gamed / Broken (exit `2`).
- `actuator serve [--host 127.0.0.1 --port 8765] [--mcp]` — Headless FastAPI + SSE HTTP server (with optional allowlisted Model Context Protocol tools via `--mcp`).
- `actuator mcp` — Restart-proof stdio MCP bridge connecting local AI coding assistants to the running Actuator server.
- `actuator stop RUN` — Stop training gracefully at end of current step and keep model.
- `actuator resume RUN [--out DIR] [--fsdp-offload]` — Continue from the latest rolling checkpoint saved whole (a newer one a save left torn is skipped, and named); give `--fsdp-offload` again for a run trained with it.
- `actuator explain RUN [--plain|--md|--json]` — Deterministic Verdict and receipt rendering.
- `actuator validate RECIPE.yaml [--json]` — Validate recipe without loading models or GPU; `--json` prints `{ok, valid, errors, warnings, summary, refused}` (the shape of `POST /v0/validate`), a refusal included (exit `2`).
- `actuator search SPEC.yaml --out DIR` — Hyperparameter search with Optuna.
- `actuator agent-docs [--json]` — Print this reference.

## Exit Codes

- `0` — Success (training completed; with `--strict-gate`, Verdict passed).
- `2` — Refused (invalid inputs/recipe) or blocked by `--strict-gate` / failed integrity check.
- `3` — Internal crash (traceback printed; verdict is unknown).
- `4` — Completed with indeterminate verdict (search).

## Key `train` and `run` Flags

- Presets (`train`): `--fast` (quick check), `--balanced` (default), `--best` (multi-epoch), `--low-memory` (4-bit NF4 QLoRA + paged 8-bit AdamW).
- Engine: `--engine {actuator,unsloth,trl,mlx}` (default `actuator` on CUDA, `mlx` on Apple Silicon).
- Evaluation:
  - `--eval fast` (default): 1-process in-memory `disable_adapter()`/`enable_adapter()` scoring + greedy EOS/repetition check (modest peak VRAM overhead).
  - `--eval strict` / `--verify-export`: Fresh-process verification of serialized export bytes + SHA256 receipt.
  - `--eval none` / `--no-eval`: Train on 100% of rows, skip evaluation.
  - `--eval judge:<model>`: Blind position-swapped pairwise LLM-as-a-judge on unseen generations.
  - `--canary`: Add general-capability forgetting canary.
  - `--strict-gate`: Block export and exit `2` on regression or generation warning (advisory by default).
- Export & output:
  - `--export {adapter,merged}` (default `adapter`, `<1s`; `merged` writes full 16-bit weights).
  - `--out DIR` and `--overwrite` (reuse/replace existing `--out`).
  - `--dry-run` (strictly read-only; zero disk writes; emits immediately runnable YAML; add `--json` for machine preview).
- Goals (`train`): `--goal {auto,sft,preference,distill,self-distill,sdft,opsd,reward,embed,rerank}` (`self-distill` / `sdft` / `opsd` learn from a hint or reference answer in each row (`hint`, `reference`, `demonstration`, `solution`, else `completion`/`answer`, or a conversation's answer) on one GPU, TRL's SDFT trainer, with `--teacher-model-kind {ema,base,live}` (default `ema`); `--teacher MODEL --teacher-weight FLOAT` add a frozen teacher's guidance to GRPO; `embed` / `rerank` train bi-encoder embeddings and cross-encoder rerankers via optional `[embed]` (`sentence-transformers>=6.0`) with `--embed-loss`, `--matryoshka-dims`, `--embed-mini-batch`, `--query-prefix`, `--document-prefix`, query-grouped splitting, and paired MRR@10 / NDCG@10 / Recall@k + Matryoshka Verdict).
- RL & safety guards: `--allow-high-lr` (override QLoRA GRPO learning-rate ceiling), `--rubric-mode {veto,score}`, `--reward-normalization {group,batch,none,per_reward}`.
- Hardware: `--gpus N` (1-GPU single-process fast path; 2+ GPUs DDP/FSDP2 via accelerate), `--fsdp-offload`, `--full-finetuning`.
- Single-GPU colocated vLLM sharing: `--vllm-weight-sharing {none,auto,shared,sleep}` (`shared` aliases 1x full weights in zero-copy VRAM with KV release between rollout and backward; `sleep` puts colocated vLLM to sleep for LoRA/4-bit).
- Low-memory full-weight training: `--optim actgra [--actgra-rank INT] [--actgra-remainder-bits {4,8}]` (CUDA BF16 full-weight training with projected Adam + stochastic rounding remainder; omits LoRA and exports `merged` by default).
- Optional ML-native closed-loop control (strictly opt-in, zero calibration passes):
  - `--preserve-kl BETA`: Live-batch KL preservation anchor via LoRA `disable_adapter()`.
  - `--replay-mix PATH:RATIO`: Deterministic replay dataset mixing (`0 < ratio < 1`).
  - `--adaptive-kl TARGET`: Multiplicative dual controller steering KL toward `TARGET`.
  - `--agem`: Project conflicting task gradients orthogonal to the active KL/retain anchor (A-GEM).
  - `--early-stop`: Stop early on dev-loss plateau via TRL `EarlyStoppingCallback` (`select_best`, `patience=3`).

## Data Curation & Vibe Post-Training (`--json`)

Drive synthetic datasets, prompt distillation, agent trace curation, and Hub publishing cleanly via JSON:

- Concept-to-dataset (zero-token plan -> small preview -> held-out-first build):
  - `actuator data plan concept.yaml [--out plan.json] --json` — Deterministic variety-axis plan, counts, estimated calls, and egress notice.
  - `actuator data preview concept.yaml [--count 5] --json` — Generate a small sample to inspect before full build.
  - `actuator data build concept.yaml --out data/run --json` — Builds `heldout.jsonl` first (disjoint seeds & deduplication), applies RL task sanity filter for GRPO (`reference >= 1.0` and `empty <= 0.0`), writes `train.jsonl` and SHA-256 `manifest.json` atomically.
- Prompt distillation (turn a system prompt into model weights):
  - `actuator data distill-prompt --system-prompt TEXT|@FILE --prompts prompts.jsonl --teacher SPEC --out data/distill [--judge SPEC] [--rubric TEXT|@FILE] [--mask-pii] --json` — Generates replies with the system prompt active, strips the system prompt from `train_no_sysprompt.jsonl` (`[user, assistant]` only), and writes `heldout_prompts.jsonl`, `distill_recipe.yaml`, and `eval_plan.json`.
- Agent traces & dataset Hub artifacts:
  - `actuator data traces LOGS --out FILE [--min-reward 1.0] [--drop-leaked] [--json]` — Import passing agent logs into a single JSONL file; redacts secrets/PII by default (pass `--drop-leaked` to drop instead).
  - `actuator data push DATASET OWNER/NAME [--public] [--dry-run] [--json]` — Validate a dataset, generate a dataset card, and push to Hugging Face Hub.
  - `actuator data search QUERY [--json]` — Search Hub datasets with license, size, and recipe fit.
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
  - `harbor:<dataset>`: Docker-sandboxed Harbor coding-agent task sets (`HARBOR_INSTALL`).
  - `openenv:<url|hf-space|docker://image>`: OpenEnv protocol WebSocket/HTTP/MCP/Docker environments (`OPENENV_INSTALL`).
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
eval_mode: fast                    # fast | strict | none
strict_gate: false
export_mode: adapter               # adapter | merged
canary: false
judge: null                        # or "openai/gpt-4o-mini"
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

run = actuator.train(
    data="my-data.jsonl",
    model="Qwen/Qwen3-4B",
    preset="balanced",
    eval_mode="fast",        # "fast" | "strict" | "judge:<model>" | "none"
    export_mode="adapter",   # "adapter" | "merged"
    strict_gate=False,
    canary=False,
    preserve_kl=0.05,        # or control=actuator.ControlConfig(...)
    out="runs/my-run",
    overwrite=True,
)
print(run.verdict.status, run.verdict.summary)
reply = run.chat("Hello")
exported = run.export(gguf="q4_k_m", imatrix=True, ollama="my-bot", out="runs/my-run-gguf")

run2 = actuator.run("recipes/catalog/sft/qwen3-4b-qlora.yaml", overwrite=True)
verdict = actuator.evaluate("runs/my-run/export-adapter", data="heldout.jsonl", against="Qwen/Qwen3-4B")
```

Direct ML-native control attachment for custom TRL trainers:

```python
from actuator import ControlConfig, attach_control
session = attach_control(trainer, ControlConfig.from_dict({"safety": {}, "preserve": {"kl_coef": 0.05}}))
```

## Local HTTP + SSE API (`actuator serve`)

- `POST /v0/train/preview` — In-process recipe & memory-fit preview.
- `POST /v0/validate` — In-process YAML recipe validation.
- `POST /v0/uploads` — Binary multipart upload (JSONL, CSV, Parquet, PDF, DOCX, images).
- `POST /v0/jobs` / `GET /v0/jobs/{id}/stream` / `GET /v0/events` — Isolated GPU jobs + SSE streaming.
- `GET /v0/jobs/{id}/explain` — Structured Verdict and receipt JSON.
- `POST /v0/chat/stream` / `POST /v0/chat/compare/stream` — Streaming chat and warm adapter-toggled Compare Chat.
- `GET /v0/doctor` / `POST /v0/addons/{name}/install` — Hardware fit and 1-click extras installer.
"""


def agent_docs_data() -> dict[str, Any]:
    """Structured machine-readable summary for ``actuator agent-docs --json``."""
    return {
        "schema": "actuator.agent-docs/v1",
        "primary_commands": [
            "ui",
            "train",
            "run",
            "chat",
            "export",
            "eval",
            "push",
            "merge",
            "recipes",
            "doctor",
        ],
        "more_commands": [
            "abliterate",
            "compress",
            "convert",
            "data",
            "env",
            "serve",
            "stop",
            "resume",
            "explain",
            "agent-docs",
            "validate",
            "search",
        ],
        "exit_codes": {"0": "success", "2": "refused_or_blocked", "3": "internal_error", "4": "indeterminate"},
        "eval_modes": ["fast", "strict", "none", "judge:<model>"],
        "export_modes": ["adapter", "merged"],
        "engines": ["actuator", "unsloth", "trl", "mlx"],
        "presets": ["fast", "balanced", "best", "low-memory"],
        "vllm_weight_sharing_modes": ["none", "auto", "shared", "sleep"],
        "custom_optimizers": ["actgra"],
        "control_flags": [
            "--preserve-kl",
            "--replay-mix",
            "--adaptive-kl",
            "--agem",
            "--early-stop",
        ],
        "data_commands": [
            "validate",
            "split",
            "generate",
            "filter",
            "plan",
            "preview",
            "build",
            "distill-prompt",
            "traces",
            "push",
            "search",
        ],
        "providers": {
            "local": ["ollama/<model>", "vllm/<model>", "local:<model>"],
            "cli": ["cli:claude", "cli:codex", "cli:agy", "cli:gemini", "cli:opencode"],
            "api": ["openai/<model>", "anthropic/<model>", "openrouter/<model>"],
        },
        "rl_environments": {
            "builtin": [
                "env:math-verify",
                "env:python-exec",
                "env:json-schema",
                "env:tool-call",
                "env:sql-exec",
                "env:format-follow",
            ],
            "external_prefixes": ["vf:", "harbor:", "openenv:"],
            "rewards": [
                "env:<name>",
                "trl:accuracy_reward",
                "format-invariants",
                "judge:<model>",
                "FILE.py:FUNCTION",
            ],
        },
        "sdk": [
            "actuator.train",
            "actuator.run",
            "actuator.run_pipeline",
            "actuator.evaluate",
            "actuator.eval",
            "actuator.export",
            "actuator.compress",
            "actuator.compress_gguf",
            "actuator.compress_rotate",
            "actuator.compress_prune",
            "actuator.check_compatibility",
            "actuator.merge",
            "actuator.abliterate",
            "actuator.convert",
            "actuator.ControlConfig",
            "actuator.attach_control",
            "actuator.LongContextClient",
            "actuator.LongContextConfig",
            "actuator.EpisodicMemory",
            "actuator.EpisodicChatSession",
            "actuator.MemoryRecord",
            "actuator.CompressedKVCache",
            "actuator.patch_chunked_moe_mlp",
            "actuator.unpatch_chunked_moe_mlp",
        ],
    }


def render_agent_docs() -> str:
    """Return the deterministic compact Markdown reference for coding agents, its install line
    the one Actuator prints everywhere (``errors.install_command``)."""
    from actuator.errors import install_command

    return (
        _DOCS_MARKDOWN.replace("HARBOR_INSTALL", install_command("harbor")).replace(
            "OPENENV_INSTALL", install_command("openenv")
        )
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="emit a compact machine-readable JSON reference instead of Markdown",
    )


def run(args: argparse.Namespace) -> int:
    if getattr(args, "as_json", False):
        print(json.dumps(agent_docs_data(), indent=2, sort_keys=True))
    else:
        print(render_agent_docs(), end="")
    return 0

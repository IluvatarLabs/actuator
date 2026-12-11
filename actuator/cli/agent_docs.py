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
- `actuator chat MODEL [--compare [BASE]] [--image FILE] [--thinking|--no-thinking] [--json]`
- `actuator export MODEL --out DIR (--gguf [--quant q4_k_m] [--imatrix] [--target-vram SIZE | --max-kld FLOAT | --allocation MASK.json] [--alloc-mode {imatrix,kl-surrogate}] [--calibration-mode {full,assistant-dense,assistant-masked,assistant-only}] [--calibration-mix FLOAT] [--context INT] [--kv-quant {f16,q8_0,q4_0}] [--prune-experts K] [--trim-vocab VAL] [--allow-unverified] [--allow-custom-runtime] [--ollama NAME [--replace]] | --merged | --vllm SCHEME | --mlx [--q-bits 4|8] | --torchao [SCHEME] | --adapter)`
- `actuator eval MODEL --eval SPEC [--data FILE] [--against BASE --out DIR] [--strict-gate]`
- `actuator push ARTIFACT --repo OWNER/NAME [--public] [--export-anyway]`
- `actuator merge CONFIG.yml --out DIR [--data FILE]`
- `actuator recipes [list [--category CAT] | fetch ID [--out FILE]]`
- `actuator doctor [--json]` — Inspect GPUs, VRAM, installed extras, and model fit.

## More Commands

- `actuator abliterate MODEL --out DIR [--data FILE]` — Directional refusal removal with Verdict.
- `actuator compress {rotate|prune|prune-gguf|slice-mlp|trim-vocab} MODEL --out PATH [flags]` — Weight rotation (SpinQuant), REAP MoE pruning (16-bit HF), and pure-GGUF structural compression (`prune-gguf --experts K`, `slice-mlp --width W`, `trim-vocab --vocab K|auto`).
- `actuator convert MODEL --out DIR [--preset standard|thorough] [--data FILE] [--dry-run]` — Rebuild a dense model with linear-attention layers (a 4x smaller conversation cache), then check its chat, long-text recall and Verdict; nothing is exported unless every check passes.
- `actuator data {validate|split|generate|filter}` — Schema validation, deduplication, PDF/DOCX QA synthesis, RL prompt filtering.
- `actuator serve [--host 127.0.0.1 --port 8765]` — Headless FastAPI + SSE HTTP server.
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
- Hardware: `--gpus N` (1-GPU single-process fast path; 2+ GPUs DDP/FSDP2 via accelerate), `--fsdp-offload`, `--full-finetuning`.
- Optional ML-native closed-loop control (strictly opt-in, zero calibration passes):
  - `--preserve-kl BETA`: Live-batch KL preservation anchor via LoRA `disable_adapter()`.
  - `--replay-mix PATH:RATIO`: Deterministic replay dataset mixing (`0 < ratio < 1`).
  - `--adaptive-kl TARGET`: Multiplicative dual controller steering KL toward `TARGET`.
  - `--agem`: Project conflicting task gradients orthogonal to the active KL/retain anchor (A-GEM).
  - `--early-stop`: Stop early on dev-loss plateau via TRL `EarlyStoppingCallback` (`select_best`, `patience=3`).

## RL Environments & Rewards (prompt-only rows or an environment as `DATA`)

`--goal auto` (the default) trains GRPO on prompt rows without a completion and on environments;
`--goal` takes `auto`, `sft`, `preference`, `distill` or `reward`, and has no `grpo` choice.

- Built-in zero-config environments (`env:`):
  `env:math-verify`, `env:python-exec`, `env:json-schema`, `env:tool-call`, `env:sql-exec`, `env:format-follow`.
- External environments:
  - `vf:<name>`: Prime Intellect `verifiers`-compatible single/multi-turn environments.
  - `harbor:<dataset>`: Docker-sandboxed Harbor coding-agent task sets (`HARBOR_INSTALL`).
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
  kind: sft                        # sft | dpo | kto | orpo | grpo | distill | reward
  dataset: my-data.jsonl           # local JSONL/JSON/CSV/Parquet/TXT or HF dataset ID
  # environment: env:python-exec   # or vf:<env> / harbor:<dataset> for agentic RL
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
        "control_flags": [
            "--preserve-kl",
            "--replay-mix",
            "--adaptive-kl",
            "--agem",
            "--early-stop",
        ],
        "rl_environments": {
            "builtin": [
                "env:math-verify",
                "env:python-exec",
                "env:json-schema",
                "env:tool-call",
                "env:sql-exec",
                "env:format-follow",
            ],
            "external_prefixes": ["vf:", "harbor:"],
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
            "actuator.doors.convert.convert_model",
            "actuator.ControlConfig",
            "actuator.attach_control",
            "actuator.LongContextClient",
            "actuator.LongContextConfig",
            "actuator.patch_chunked_moe_mlp",
            "actuator.unpatch_chunked_moe_mlp",
        ],
    }


def render_agent_docs() -> str:
    """Return the deterministic compact Markdown reference for coding agents, its install line
    the one Actuator prints everywhere (``errors.install_command``)."""
    from actuator.errors import install_command

    return _DOCS_MARKDOWN.replace("HARBOR_INSTALL", install_command("harbor"))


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

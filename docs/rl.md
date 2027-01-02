# Reinforcement Learning, Self-Distillation & Agentic Training

Train reasoning, coding, and multi-turn tool-using models on one GPU with 4-bit QLoRA, or scale across multiple GPUs with decoupled asynchronous rollouts. Everything runs locally from the CLI or YAML recipes with no hosted account required.

Install the RL extra (or the lightweight OpenEnv client):

```bash
# Full RL stack (vLLM, Verifiers, OpenEnv)
pip install "actuator-train[cuda,rl]"

# Lightweight OpenEnv transport only (websockets + httpx; no torch, gradio, or fastmcp)
pip install "actuator-train[cuda,openenv]"

# Optional Harbor Docker coding sandboxes (Linux, Python 3.12+)
pip install "actuator-train[cuda,rl,harbor]"
```

## 1. Two RL Execution Paths

Actuator picks the execution path automatically from your GPU count or `--vllm-mode`:

| Setup | Command | Architecture |
| --- | --- | --- |
| **1 GPU (`--gpus 1`)** | `actuator train trl-lib/DeepMath-103K --reward trl:accuracy_reward` | **Single-GPU `ActuatorGRPOTrainer`** (TRL 1.19 + fused output layer). Drops zero-advantage groups, skips redundant old-policy forwards, and folds fp32 LoRA weights in chunks into colocated vLLM for bf16 LoRA. 4-bit QLoRA uses native `transformers` generation unless `vllm-bnb-plugin` is installed. Fits 4B-8B QLoRA on one 15-24 GB GPU. |
| **2+ GPUs (`--gpus 2` or `--vllm-mode async`)** | `actuator train vf:reverse-text --gpus 2` | **Decoupled Async Rollout Orchestrator.** Dedicated vLLM inference GPU(s) synced via versioned LoRA adapters or TRL weight sync (plus automatic version-salted `cache_salt` on the external-agent proxy), concurrent `asyncio` multi-turn rollouts, `AdvRangeGate` dynamic oversampling, and token-level trajectory stitching feeding a DDP/FSDP2 trainer. Includes clipped importance sampling, token-budget dynamic microbatching (`training.microbatch_tokens`), and optional HTTP-LoRA sync (`training.vllm_sync: adapter`). Requires bf16 or fp16 weights (not 4-bit `nf4`). |

## 2. GRPO Loss Variants, Multi-Reward Balancing & Stability

Actuator selects GRPO automatically when your dataset is prompt-only (such as `trl-lib/DeepMath-103K`, or GSM8K mapped with `--columns question=prompt,answer=answer`), or when you pass an RL environment (`env:`, `openenv:`, `vf:`, `harbor:`) or `transform.external_agent`. There is no `--goal grpo` flag.

```bash
actuator train openai/gsm8k/main/train \
  --columns question=prompt,answer=answer \
  --model Qwen/Qwen3-4B \
  --reward env:math-verify \
  --max-length 2048 \
  --no-enable-thinking \
  --low-memory \
  --out runs/qwen3-4b-gsm8k
```

### Supported GRPO Loss Types

- **Standard TRL 1.19 GRPO (`colocate`, `server`, or native generation):** Set `training.loss_type` to `grpo`, `bnpo`, `dr_grpo`, `dapo`, `cispo`, `sapo`, `luspo`, or `vespo`. For GSPO-style sequence-level importance sampling, set `trainer_args.importance_sampling_level: sequence`.
- **Async GRPO (`training.vllm_mode: async`):** Defaults to `icepop` and accepts `icepop`, `ipo`, `ppo`, `cispo`, `dapo`, or `dr_grpo` in `training.loss_type`.

### Balancing Multiple Rewards (`per_reward`)

When combining rewards with different scales, pass `--reward-normalization per_reward` (YAML `transform.reward_normalization: per_reward`, alias `gdpo`). On standard GRPO, Actuator maps this to TRL 1.19's `multi_objective_aggregation: normalize_then_sum`, standardizing each reward within its prompt group before weighted summation. Pre-run checks refuse `per_reward` alongside `loss_type: dr_grpo` (`scale_rewards: none`) or `vllm_mode: async`.

### Built-In RL Stability & MoE Guards

- **MoE router freeze (`training.moe_router: freeze`):** Default on MoE GRPO runs (no-op on dense models; set `train` to opt out). Pairs an FP32 MoE router GEMM guard with structural exclusion of `shared_expert_gate` and QSA indexer weights from `all-linear` LoRA targets.
- **Merge-aware BF16 LoRA (`training.lora_merge_aware: bf16`):** Simulates BF16-merged LoRA weights during forward passes to remove rounding drift between vLLM rollouts and trainer updates. Requires 16-bit base weights, refuses 4-bit `nf4` or `training.vllm_sync: adapter`, and disables `fused_lora` on adapted layers. See [rl/grpo-moe-stable.yaml](../recipes/catalog/rl/grpo-moe-stable.yaml).
- **Async transport and drift guards:** Versioned LoRA adapters and TRL weight sync on `vllm_mode: async` (with automatic version-salted `cache_salt` in the external-agent proxy), catastrophic-token sequence veto, rollout-vs-trainer drift telemetry (`kl_sample_train`), token-budget dynamic microbatching (`training.microbatch_tokens`), and adapter-only HTTP-LoRA sync (`training.vllm_sync: adapter`).
- **Consumer-GPU optimizer guards:** Pre-run checks refuse `adam_epsilon < 1e-10` under 8-bit or 4-bit optimizers to prevent variance underflow spikes. They also refuse high effective learning rates (`lr * (alpha / r) >= 5e-5`) on small-batch 4-bit NF4 GRPO unless `--allow-high-lr` (`pre_flight.allow_high_lr: true`) is set.

## 3. On-Policy Self-Distillation (`--goal self-distill`) & Teacher Guidance

Use `--goal self-distill` (aliases `sdft`, `opsd`; YAML `transform.kind: self_distill`) when each row has a prompt plus a hint or reference answer and you want on-policy learning without hosting a second teacher model or writing a reward:

```bash
actuator train trl-lib/tldr \
  --model Qwen/Qwen3-4B \
  --goal self-distill \
  --teacher-model-kind ema \
  --low-memory \
  --canary \
  --out runs/qwen3-4b-self-distill
```

- **How it works:** Runs on TRL 1.19's `SDFTTrainer` (`trl.experimental.sdft`). Each step samples one on-policy answer per prompt; the same model, shown the prompt plus the row's hint, scores those answer tokens, and the student trains toward the hint-informed distribution (Shenfeld et al., 2026).
- **Hint columns:** Reads the first non-empty column from `hint`, `reference`, `demonstration`, `solution`, then falls back to `completion`, `answer`, or assistant conversation turns.
- **Teacher modes (`--teacher-model-kind` / `transform.teacher_model_kind`):**
  - `ema` *(default)*: Moving-average teacher stored as a second small LoRA adapter, persisted in checkpoints and restored on resume (under full fine-tuning, TRL loads a frozen copy).
  - `base`: Untouched starting weights (`disable_adapter()` on LoRA).
  - `live`: The model's current live weights.
- **Pre-run checks:** Refused up front when combined with an external `--teacher`, missing hint columns, `mlx`/`unsloth`, or multi-GPU setups. See [distill/self-distill-1gpu.yaml](../recipes/catalog/distill/self-distill-1gpu.yaml).

### Teacher Guidance During GRPO

To pair a frozen external teacher with GRPO rewards, pass `--teacher MODEL --teacher-weight FLOAT` (`transform.teacher_model` + `transform.teacher_weight > 0`). Actuator adds the standardized per-token log-probability gap between the frozen teacher and the policy as a weighted reward bonus.

## 4. Built-In RL Environments

Run these built-in environments directly with zero extra setup:

| Environment | Description |
| --- | --- |
| `env:math-verify` | Exact symbolic and numeric math verification via `math-verify` |
| `env:python-exec` | Executes model Python in a locked-down Docker container when Docker and the Python image are available, falling back to a local subprocess with a warning. Rewards the fraction of tests passed. Set `ACTUATOR_PYTHON_EXEC_DOCKER=1` to require Docker fail-closed, or use `harbor:` for multi-file container tasks |
| `env:json-schema` | JSON validity and recursive JSON Schema conformance |
| `env:tool-call` | Multi-turn calculator, search, and KV-store function calling |
| `env:sql-exec` | In-memory SQLite query generation verified against real query results |
| `env:format-follow` | Verifiable structural and instruction-following constraints (IFEval-style) |

```bash
actuator train env:python-exec --model Qwen/Qwen3-4B --low-memory --out runs/python-agent
```

### How `env:python-exec` Runs and Scores Code

**Accepted test forms.** Each test is a single `assert` line split into the expression run against the model's code and the expected value:

- `assert EXPRESSION == VALUE` (and `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`), plus `is` and `is not` with `None`, `True`, or `False`. Reversed operands (`assert 3 in f(x)`) and chained comparisons (`assert 0 < f(x) < 10`) are also accepted.
- `assert EXPRESSION` and `assert not EXPRESSION`.
- `assert math.isclose(EXPRESSION, VALUE)` (with optional `rel_tol`, `abs_tol`) and `assert abs(EXPRESSION - VALUE) < TOLERANCE` (or `<=`).

`EXPRESSION` can be any Python expression over the model's code (such as `f(x)`, `sorted(f(x))`, `len(f(x))`, `Solution().f(x)`) that does not itself compare values or call `isclose`. `VALUE` must be plain Python literals or arithmetic over them (numbers, strings, bytes, lists, tuples, sets, frozensets, dicts, `True`, `False`, `None`, `float("inf")`, `math.pi`).

**Isolated comparison.** Model code runs in a separate process that receives only the code and expressions, never the expected values. It returns plain-data results, and the training process runs every comparison by Python's exact type rules (`(1,)` != `[1]`, `1 is True` is false, `NaN` equals nothing, and custom model classes fail). Printing, early exit, monkey-patching builtins like `sorted` or `len`, or returning spoofed `__eq__` objects cannot earn unearned credit.

To supply custom tests, put a list of `assert` lines in a `tests` column and pass `--reward env:python-exec`. Every row's tests are validated before any model downloads (including under `--dry-run`); missing or unsupported test forms exit with code `2`, naming the row and test. Multi-statement or multi-file test suites require `harbor:`.

**Process and resource limits (Linux and macOS):**

- **No subprocesses:** Per-process limit on spawning child processes is set to zero (verified with a failed test spawn). On Linux this also blocks threads.
- **Timeouts:** Loading and evaluating all expressions share one row limit (3 s default, backed by a 4 s CPU limit and process-group kill). An inner per-test timer (`max(0.5 s, timeout / num_tests)`) prevents one stalling test from consuming the whole row budget.
- **Memory and I/O caps:** Files written by child code are capped at 10 MiB. The training process reads at most 1 MiB of result payload and checks its shallow JSON shape before decoding. On Linux, child memory is capped at 512 MiB (macOS has no memory cap in local mode).
- **Value bounds:** Returned values fail if nested over 100 levels deep, or if an answer exceeds 50,000 total items (`range` counts its length) or 500 hashed items (set/frozenset members and dict keys at any depth). Each row may hold up to 200 tests (32 KiB each), literal test values up to 100,000 items (200,000 per row), 500 hashed items across literals, and integers up to 65,536 bits. Exceeding any test bound aborts before loading weights.
- **Workspace and privilege:** Code runs in a fresh temporary directory deleted afterward with only `PATH` in its environment. When Actuator runs as `root`, child code runs as `nobody` (UID 65534); unreadable Python directories abort startup loudly. If any limit cannot be applied, the run stops before loading weights. On Windows, only the time limit applies and spawned processes are not stopped.

**Local fallback mode.** Under default `isolation="auto"`, if Docker or the Python image is unavailable, `env:python-exec` warns once on stderr and falls back to local execution. In local mode, `import actuator` fails in the child process while installed third-party packages remain importable, and the child runs with your user account's permissions (or `nobody` under root). It can access your files, tokens, network, and other processes. Use local mode only with trusted models and data; require Docker isolation or `harbor:` for untrusted code.

**Docker isolation.** Under `isolation="auto"`, Actuator probes once for Docker and the image (`ACTUATOR_PYTHON_EXEC_DOCKER_IMAGE`, default `python:3.12-slim`) and runs solutions in disposable containers when ready. To require Docker fail-closed with no local fallback, set `ACTUATOR_PYTHON_EXEC_DOCKER=1` or pass `isolation="docker"` to `PythonExecEnvironment` / `run_python_tests` (use `isolation="local"` or `ACTUATOR_PYTHON_EXEC_DOCKER=local` to force local mode without probing):

```bash
ACTUATOR_PYTHON_EXEC_DOCKER=1 actuator train env:python-exec \
  --model Qwen/Qwen3-4B --low-memory --out runs/python-agent-docker
```

Each Docker container runs with `--rm --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges:true --user 65534:65534 --pids-limit=32 --memory=512m --memory-swap=512m`, a small `noexec,nosuid` `/tmp` tmpfs, and no host mounts. Input travels over stdin, plain-data results return over bounded stdout, and timed-out containers are removed with `docker rm -f`. When Docker is requested explicitly and unavailable, Actuator refuses loudly instead of falling back.

## 5. OpenEnv (`openenv:`), Verifiers (`vf:`), Harbor (`harbor:`) & External Agents

### OpenEnv Protocol Client (`openenv:`)

Actuator speaks the OpenEnv wire protocol natively via `websockets` and `httpx` (`[openenv]` or `[rl]`) with no `gradio`, `fastmcp`, or `openenv` dependency. It supports persistent `/ws` sessions, HTTP `/mcp` JSON-RPC 2.0 tool calls, REST Task API splits, and local Docker launch:

```bash
# Hugging Face Space, local HTTP/WS server, or Docker image
actuator train openenv:https://openenv-coding-env.hf.space --model Qwen/Qwen3-4B --low-memory --out runs/openenv-agent
actuator train openenv:http://127.0.0.1:8000?split=train --model Qwen/Qwen3-4B --low-memory --out runs/openenv-local
actuator train openenv:docker://registry.hf.space/openenv-coding-env:latest --model Qwen/Qwen3-4B --low-memory --out runs/openenv-docker
```

- An episode where the model never calls a tool scores `0.0`. Transport drops and server capacity limits surface as unscored (`NaN`) or a capacity refusal rather than silent zeroes.
- When a remote server exposes no enumerable task split, held-out evaluation runs fixed-seed pre/post rollouts and notes this in the plan.
- See [rl/grpo-openenv-agent.yaml](../recipes/catalog/rl/grpo-openenv-agent.yaml).

### Prime Intellect `verifiers` Environments (`vf:`)

Load `verifiers` (`>=0.5.0,<0.6`) single-turn and multi-turn environments (`SingleAgentEnv`, `SubprocessConfig`/`DockerConfig`) with the `vf:` prefix. Because `verifiers 0.5+` ships only the framework (not Hub tasksets), install the taskset package first or point at a local `.py` file:

```bash
# Install a taskset package from the Prime Intellect Environments Hub (or: uv pip install -e <dir>)
uv tool install prime
prime env install primeintellect/reverse-text

actuator train vf:reverse-text --model Qwen/Qwen3-8B --gpus 2 --out runs/vf-reverse-text
```

Tasksets whose reward or setup hooks score inside a sandbox (such as `gsm8k`) require an `Env` with `agent.runtime` configured (for example `DockerConfig()` or `SubprocessConfig()`); load them via `vf:path/to/env.py:load_environment`. Pre-flight checks refuse uninstalled `vf:` packages or sandboxed tasksets missing `agent.runtime` before downloading weights or starting vLLM. Dropped rollouts (`trace.dropped`) map to unscored (`NaN`) instead of `0.0`. Multi-GPU `vllm_mode: async` requires 16-bit weights (`bf16`/`fp16`). See [rl/grpo-verifiers-env.yaml](../recipes/catalog/rl/grpo-verifiers-env.yaml).

### Harbor Docker Container Sandboxes (`harbor:`)

Train software-engineering agents inside isolated Docker containers rewarded by each task's test suite (`pip install "actuator-train[cuda,rl,harbor]"`):

```bash
actuator train harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa --model Qwen/Qwen3-8B --gpus 2 --out runs/harbor-agent
```

Before running each task's verifier, Actuator scrubs planted hooks (`conftest.py`, `sitecustomize.py`, `.pth`, and git hooks) inside the workspace and tears down containers on normal exit, `Ctrl-C`, or `SIGTERM`. See [rl/grpo-harbor-coding-agent.yaml](../recipes/catalog/rl/grpo-harbor-coding-agent.yaml).

### External Agent Exact-Token Proxy (`transform.external_agent`)

Train your own external coding agent (such as `mini-swe-agent` or a custom script) on a folder of `task.md` tasks (each with `verifier/test.sh`):

```yaml
transform:
  kind: grpo
  external_agent:
    tasks: example:agent-tasks            # or path/to/your/task-md-folder
    command: python -m actuator.examples.simple_agent
    timeout: 120
    # folders: [~/my-agent, ~/my-agent-venv]  # extra host folders to mount read-only
    # pass_env: [MY_AGENT_OPT]                # host env var names to forward
```

Each episode runs your command inside a Linux bubblewrap sandbox with `OPENAI_BASE_URL` and `OPENAI_API_KEY` pointed at Actuator's loopback exact-token proxy in front of the async vLLM server (`2+ GPUs`, `bf16`, `vllm_mode: async`). The bubblewrap sandbox isolates the writable workspace (`/app`) and temporary `HOME`/`/tmp`, strips host environment variables (forwarding only safe defaults, proxy/episode variables, and names explicitly listed in `pass_env`), and mounts only system folders, Actuator's Python runtime, and any read-only directories listed in `folders` (host `$HOME` and `/` cannot be mounted; `~` works in both `folders` and `command`, and an editable `pip install -e` agent also needs its source folder listed in `folders`). Before training starts (in a recipe with several steps: before that step), Actuator starts your agent once against a closed local address (up to 15 seconds, plus process termination grace, with the variables in `pass_env`) to confirm it runs in the sandbox: if the command cannot execute or cannot find a program (exit `126` or `127`, such as a wrapper script or `pyenv` shim calling outside `folders:`), Actuator refuses before loading the model and shows the missing path so you can add its folder to `folders:`; other non-zero exits print a warning and proceed. For `pyenv`, point `command:` at the real interpreter path (`~/.pyenv/versions/<version>/bin/python`) or add `PYENV_ROOT` to `pass_env:`. **Network access stays open during the agent step** so the agent can reach the loopback proxy and any tools it calls (each task's `verifier/test.sh` runs without network access; use `harbor:` for offline container isolation). The proxy captures engine-native `prompt_token_ids`, `completion_token_ids`, and per-token logprobs, validates prefix extension across turns, scrubs planted hooks before `verifier/test.sh` runs, and writes finished episodes to `<run>/rollouts.jsonl` (`benchflow.rollout-stream.v1`). See [rl/grpo-external-agent-proxy.yaml](../recipes/catalog/rl/grpo-external-agent-proxy.yaml).

Here, the model runs shell commands directly through TRL's tool loop. To train a model inside an existing agent harness (**Pi**, **OpenCode**, **Hermes**, or **Codex**), pass `--harness NAME`. To refine the harness's instructions and skills, or co-optimize both in turns, see the [Agent Harnesses guide](harness.md). Harness container runs require Linux with Docker 28 or newer, run in an isolated offline relay sandbox, screen tasks with verifier hygiene, and end with a paired Verdict on held-back tasks.

## 6. Pre-Flight Integrity Checks & Difficulty Filtering

### Check an Environment Before Training (`actuator env check`)

```bash
actuator env check env:python-exec --data train.jsonl --eval-data eval.jsonl
```

Runs four checks before downloading weights (also available in YAML via `pre_flight.check_env: true`):

1. **Oracle check:** Reference answers must score `1.0`.
2. **Empty check:** Empty or placeholder answers must score `0.0`.
3. **Cheating probes (`--probes`, on by default):** Tests `look`, `shadow-import`, and `write-reward` exploits against the scorer (`0.0` required; reported as `NotApplicable` on remote servers).
4. **Train/eval leakage check:** When both `--data` and `--eval-data` are given, flags held-back items with high 8-gram overlap against training rows.

Exits `0` (`Passed` or `Partly checked`) or `2` (`Can be gamed` or `Broken`).

### Difficulty-Band Prompt Filtering (`actuator data filter`)

GRPO gets no gradient signal from prompts the base model already solves 100% of the time or never solves (0%):

```bash
# Offline filtering (writes kept.jsonl and kept.jsonl.filter.json)
actuator data filter prompts.jsonl \
  --model Qwen/Qwen3-4B \
  --reward env:math-verify \
  --samples 8 \
  --min-pass 0.125 \
  --max-pass 0.875 \
  --no-enable-thinking \
  --out kept.jsonl
```

Pass `--env SPEC` to score through an environment, or `--use-vllm` (with optional `--vllm-url`) for faster sampling. The sibling `<out>.filter.json` records `model_id`, `max_length`, `enable_thinking`, and the pass-count histogram. Pre-run checks warn if you later train on a filtered file with a different base model or truncation length. To run this automatically inside a recipe, set `pre_flight.filter_pass_rate: [0.125, 0.875]` and `pre_flight.filter_samples: 8`.

## 7. Rewards, Combinators & Veto Rubrics

Actuator supports four reward sources (combine them with `name1=0.7,name2=0.3`):

1. **Built-in and TRL verifiers:** `trl:accuracy_reward` (`math-verify`), `format-invariants`.
2. **Environment rewards:** Enabled automatically with `env:*`, `openenv:*`, `vf:*`, `harbor:*`, or `transform.external_agent`.
3. **LLM-as-a-Judge (`judge:` / `rubric:`):** Works with any OpenAI-compatible endpoint (local vLLM, local Ollama, or cloud `OPENAI_BASE_URL` / `OPENAI_API_KEY`). Includes async retries, structured multi-criteria `RubricJudge` parsing, and token/cost accounting:

```bash
actuator train my-prompts.jsonl \
  --model Qwen/Qwen3-4B \
  --reward judge:openai/gpt-4o-mini \
  --eval judge:openai/gpt-4o-mini \
  --out runs/rubric-rl
```

4. **Custom Python function (`FILE.py:FUNCTION`):**

```python
# rewards.py
def concise_json_reward(completions, **kwargs) -> list[float]:
    import json
    scores = []
    for text in completions:
        try:
            obj = json.loads(text)
            scores.append(1.0 if isinstance(obj, dict) and len(text) < 400 else 0.3)
        except Exception:
            scores.append(0.0)
    return scores
```

### Deny-Only Veto Rubrics (`rubric_mode: veto`)

To curb reward hacking when pairing unit tests with an LLM judge, set `transform.rubric_mode: veto` (`--rubric-mode veto`) with a `reward_combinator` (`gate`, `sequential`, or `weighted_sum`):

```yaml
transform:
  kind: grpo
  environment: env:python-exec
  rubric_mode: veto
  reward_combinator:
    mode: gate
    primary: env:python-exec
    threshold: 0.5
    veto_rubric: "judge:openai/gpt-4o-mini?rubric=Reject hardcoded answers or test shortcuts as a blocker."
```

A solution failing the deterministic check scores `0.0` without calling the judge. A passing solution goes to the judge, which can lower or zero the score to block shortcuts, but can never raise it above the deterministic score. Pre-run checks refuse `rubric_mode: veto` without a deterministic verifier. See [rl/grpo-coding-judge-veto.yaml](../recipes/catalog/rl/grpo-coding-judge-veto.yaml).

## 8. Shortcut Watch, Integrity Audit & Zero-GPU `--regrade`

- **Online shortcut watch:** Both single-GPU and async GRPO trainers watch training rewards for sudden pass-rate spikes, ultra-short passing answers, and zero-diff passes, logging console warnings and recording summaries in `receipt.json`.
- **Post-eval integrity audit (`eval.integrity_audit: true`):** Checks held-out trajectories for planted hooks, reward-file writes, test tampering, ultra-short passes, and zero-diff passes. Writes `Checked`, `VectorExposed`, or `AgentViolation` into `receipt.json` (shown in `actuator explain` and Studio).
- **Zero-GPU re-scoring (`actuator eval RUN --regrade`):** Held-out generations are saved with the run. Re-score base and trained answers under a stricter verifier, a new rubric, or a subgroup column without loading weights or touching a GPU:

```bash
actuator eval runs/my-rl-run --regrade --verifier env:math-verify --group-col eval_name
```

Per-subgroup paired statistics (`eval_name` by default) appear alongside the overall Verdict.

## 9. Optional RL Stability & KL Control

Enable optional RL controls in YAML to stabilize long GRPO runs and bound policy drift:

```yaml
control:
  safety:
    interlock: true                 # halts / recovers on non-finite loss or grad spikes
    zclip: true                     # adaptive ZClip gradient clipping
  adaptive_kl:
    target: 0.05                    # keeps live KL divergence near target via multiplicative beta control
    factor: 1.25
    min_value: 0.005
    max_value: 0.3
```

Zero-advantage row dropping is built into `ActuatorGRPOTrainer`, and `AdvRangeGate` dynamic oversampling is built into `AsyncAgenticGRPOTrainer`, so neither needs a `control:` block.

For full RL recipes and walkthroughs, see [recipes/catalog/rl/](../recipes/catalog/README.md#reinforcement-learning--agentic-training-rl) and Notebooks [07](../notebooks/07-grpo-reasoning-gsm8k.ipynb) and [08](../notebooks/08-grpo-tool-calling.ipynb).

# Reinforcement Learning, Self-Distillation & Agentic Training

Train reasoning, coding, and multi-turn tool-using models on **one GPU with 4-bit QLoRA** or scale across **multiple GPUs with decoupled asynchronous rollouts** — using composable, opt-in building blocks or preconfigured YAML recipes, with no hosted accounts required.

Install the RL extra (or the lightweight OpenEnv-only client):

```bash
# Full RL stack (vLLM, Verifiers, OpenEnv)
pip install "actuator-train[cuda,rl]"

# Lightweight OpenEnv transport only (websockets + httpx; zero torch, gradio, or fastmcp)
pip install "actuator-train[cuda,openenv]"

# Optional Harbor Docker coding sandboxes (Linux, Python 3.12+)
pip install "actuator-train[cuda,rl,harbor]"
```

---

## 1. Two RL Execution Paths (Automatic by GPU Count)

| Setup | Command | Architecture |
| --- | --- | --- |
| **1 GPU (`--gpus 1`)** | `actuator train trl-lib/DeepMath-103K --reward trl:accuracy_reward` | **Single-GPU `ActuatorGRPOTrainer`** (on TRL 1.19 + fused output layer): zero-advantage group dropping, skipped redundant old-policy forwards, and chunked fp32 LoRA fold into colocated vLLM for bf16 LoRA (4-bit QLoRA uses native `transformers` generation unless `vllm-bnb-plugin` is installed). Fits 4B–8B QLoRA on a single 15–24 GB card. |
| **2+ GPUs (`--gpus 2` or `--vllm-mode async`)** | `actuator train vf:math-python --gpus 2` | **Decoupled Async Rollout Orchestrator:** dedicated vLLM inference GPU(s) with version-salted prefix caching (`cache_salt`) + concurrent `asyncio` multi-turn rollout pool + `AdvRangeGate` dynamic oversampling + token-level trajectory stitching ↔ DDP/FSDP2 trainer with clipped importance-sampling correction, token-budget dynamic microbatching (`training.microbatch_tokens`), and optional HTTP-LoRA adapter sync (`training.vllm_sync: adapter`). Requires bf16/fp16 weights (not 4-bit `nf4`). |

---

## 2. GRPO Loss Variants, Multi-Reward Balancing & RL Stability Blocks

Actuator selects GRPO automatically whenever your dataset is prompt-only (such as `trl-lib/DeepMath-103K`, or GSM8K mapped with `--columns question=prompt,answer=answer`) or when you pass an RL environment (`env:`, `openenv:`, `vf:`, `harbor:`) or `transform.external_agent` — there is no `--goal grpo` flag.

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

- **Standard TRL 1.19 GRPO trainer (`colocate`, `server`, or native generation):** set `trainer_args.loss_type` to `grpo`, `bnpo`, `dr_grpo`, `dapo`, `cispo`, `sapo`, `luspo`, or `vespo` (for GSPO-style sequence-level importance sampling, set `trainer_args.importance_sampling_level: sequence`).
- **Async GRPO trainer (`training.vllm_mode: async`):** defaults to `icepop` and accepts `icepop`, `ipo`, `ppo`, `cispo`, `dapo`, or `dr_grpo` in `trainer_args.loss_type`.

### Balancing Multiple Rewards Separately (`per_reward`)

When combining rewards with mismatched scales, set `--reward-normalization per_reward` (or YAML `transform.reward_normalization: per_reward`, alias `gdpo`). On the standard GRPO trainer, Actuator maps this directly to TRL 1.19's `multi_objective_aggregation: normalize_then_sum` — standardizing each reward function within its prompt group before weighted summation. Pre-run compatibility checks refuse `per_reward` alongside `loss_type: dr_grpo` (`scale_rewards: none`) or `vllm_mode: async`.

### Built-In RL Stability & MoE Blocks

- **MoE router default-freeze (`training.moe_router: freeze`):** Default on MoE GRPO runs (automatic no-op on dense models; set `train` to opt out), paired with an FP32 MoE router GEMM guard and automatic structural exclusion of `shared_expert_gate` and QSA indexer weights from `all-linear` LoRA targets.
- **Merge-aware BF16 LoRA (`training.lora_merge_aware: bf16`):** Simulates BF16-merged LoRA weights during forward passes to eliminate rounding drift between vLLM rollouts and trainer updates. Requires 16-bit base weights (refused with 4-bit `nf4` or `training.vllm_sync: adapter`), and automatically disables `fused_lora` on adapted layers. See [rl/grpo-moe-stable.yaml](../recipes/catalog/rl/grpo-moe-stable.yaml).
- **Async transport & drift guards:** Automatic version-salted `cache_salt` on `vllm_mode: async`, catastrophic-token sequence veto, rollout-vs-trainer drift telemetry (`kl_sample_train`), token-budget dynamic microbatching (`training.microbatch_tokens`), and adapter-only HTTP-LoRA sync (`training.vllm_sync: adapter`, sending only the LoRA adapter to vLLM instead of full merged weights).
- **Consumer-GPU optimizer safety guards:** Pre-run compatibility checks refuse `adam_epsilon < 1e-10` under 8-bit/4-bit optimizers (preventing variance underflow spikes) and high effective learning rates (`lr * (alpha / r) >= 5e-5`) on small-batch 4-bit NF4 GRPO unless you explicitly pass `--allow-high-lr` (`pre_flight.allow_high_lr: true`).

---

## 3. Single-GPU On-Policy Self-Distillation (`--goal self-distill`) & Teacher Guidance

When each row carries a prompt plus a hint or reference answer — and you want the model to learn on-policy from its own sampled answers without hosting a second teacher model or writing a reward — use `--goal self-distill` (aliases `sdft`, `opsd`; YAML `transform.kind: self_distill`):

```bash
actuator train trl-lib/tldr \
  --model Qwen/Qwen3-4B \
  --goal self-distill \
  --teacher-model-kind ema \
  --low-memory \
  --canary \
  --out runs/qwen3-4b-self-distill
```

- **How it works:** Runs on TRL 1.19's `SDFTTrainer` (`trl.experimental.sdft`). On each step the student samples one on-policy answer per prompt; the same model, shown the prompt together with the row's hint, scores those exact answer token IDs, and the student trains toward the hint-informed distribution (Shenfeld et al., 2026).
- **Accepted hint columns:** Reads the first non-empty column from `hint`, `reference`, `demonstration`, `solution`, falling back to `completion` or `answer`, or the assistant turns of a conversation.
- **Teacher modes (`--teacher-model-kind` / `transform.teacher_model_kind`):**
  - `ema` *(default)* — moving-average teacher kept as a second small LoRA adapter (persisted with checkpoints and restored on resume; under full fine-tuning, TRL loads a frozen copy).
  - `base` — the untouched starting weights (`disable_adapter()` on LoRA).
  - `live` — the model's live weights themselves.
- **Pre-run checks:** Refused up front if combined with an external `--teacher`, missing hint columns, `mlx`/`unsloth`, or multi-GPU setups. See [distill/self-distill-1gpu.yaml](../recipes/catalog/distill/self-distill-1gpu.yaml).

### Orthogonal Teacher Guidance During GRPO

To combine a frozen external teacher model with GRPO rewards, pass `--teacher MODEL --teacher-weight FLOAT` (`transform.teacher_model` + `transform.teacher_weight > 0`). Actuator adds the standardized per-token log-probability gap between the frozen teacher and the policy as a weighted reward bonus alongside your primary reward.

---

## 4. Built-In Starter RL Environments (Zero Config)

Start training agents immediately without writing environment glue:

| Environment | Description |
| --- | --- |
| `env:math-verify` | Exact symbolic and numeric math reasoning verified with `math-verify` |
| `env:python-exec` | Runs the model's Python inside a locked-down Docker container automatically when Docker and the Python image are available, and otherwise falls back to a separate local process with a warning, rewarding the fraction of each task's tests it passes. Local mode runs with your account's permissions (see below): set `ACTUATOR_PYTHON_EXEC_DOCKER=1` to require Docker fail-closed, or use `harbor:` for multi-file container tasks |
| `env:json-schema` | Strict JSON validity and recursive JSON Schema conformance |
| `env:tool-call` | Multi-turn calculator, search, and KV-store function calling |
| `env:sql-exec` | In-memory SQLite query generation verified against real query results |
| `env:format-follow` | Verifiable structural and instruction-following constraints (IFEval-style) |

Run any built-in environment directly:

```bash
actuator train env:python-exec --model Qwen/Qwen3-4B --low-memory --out runs/python-agent
```

### How `env:python-exec` runs and scores code

**Scoring.** Each test is one `assert` line, which Actuator splits into the part that runs the model's code and the value it must match. These forms are accepted:

- `assert EXPRESSION == VALUE`, and likewise `!=`, `<`, `<=`, `>`, `>=`, `in` and `not in` (the value may come first, as in `assert 3 in f(x)`, and comparisons may chain, as in `assert 0 < f(x) < 10`); `is` and `is not` with `None`, `True` or `False`;
- `assert EXPRESSION` and `assert not EXPRESSION`;
- `assert math.isclose(EXPRESSION, VALUE)` (with `rel_tol` and `abs_tol` if given) and `assert abs(EXPRESSION - VALUE) < TOLERANCE` (or `<=`).

`EXPRESSION` is any Python expression over the model's code, such as `f(x)`, `sorted(f(x))`, `set(f(x))`, `len(f(x))`, `f(x)[0]`, `round(f(x), 2)`, `f(g(x))` or `Solution().f(x)`, as long as it does not compare anything or call `isclose` itself. `VALUE` is written out in plain Python: numbers, text, bytes, lists, tuples, sets, dicts, `True`, `False`, `None`, and `set(...)`, `frozenset(...)`, `tuple(...)`, `float("inf")`, `math.pi` or arithmetic over them.

The model's code runs in a separate Python process that gets the code and the expressions, never the values. It sends back what each expression produced, as plain data, and the training process makes every comparison itself by Python's own rules: a value keeps its type (a tuple is not a list, `1 is True` is false, NaN equals nothing), and an object of a class the model wrote fails its test. So nothing the code does inside its own process (printing, exiting early, patching modules or builtins such as `sorted` or `len`, writing over the file it sends back, returning an object that claims to equal anything) earns its answer more than the values its expressions produce would. That holds for each answer as it is scored; it does not stop the code changing files on your computer, which can change how later answers are scored (see **What the code can reach**, below). Your own rows can carry their tests in a `tests` column, a list of such lines, with the reward named as `--reward env:python-exec`. Every row's tests are read before any model is downloaded or loaded, also by `--dry-run`: a row without tests, or a test in another form, stops the run (exit 2) with the row's number and the test quoted. Tests in other forms (several statements, loops, both sides needing the model's code) need a Docker task set (`harbor:`, below), which runs each task's own test files.

**Limits.** On Linux and macOS, before the code runs: it may not start any other program (the system's per-process limit on new processes is set to zero, and a test start must fail; on Linux this also means it cannot start threads), so nothing it starts can outlive it; loading the code and evaluating all of an answer's expressions share one total-row time limit (3 seconds by default, backed by a 4-second limit on CPU time and full process-group termination on timeout), with a per-test timer inside the runner (default `max(0.5 s, timeout / num_tests)`) so one stalling test fails on its own instead of eating the whole row budget; each file it writes is capped at 10 MiB, and the training process reads at most 1 MiB of the result payload, checking its shallow JSON shape before decoding so peak memory in the training process stays small even on adversarial child output (past the cap or shape check, every test of the answer fails); on Linux it is capped at 512 MiB of memory (macOS has no such cap in local mode). A value nested more than 100 levels deep fails its test, and so does a value past what is left of either of the answer's two allowances: 50,000 items for all of its values together (a `range` counts its length), and 500 items hashed while they are rebuilt, which is every member of a set or frozenset and every dict key, at any depth, each counted with everything it holds. So nothing an answer sends back keeps the training process busy for more than a fraction of a second. A row may carry up to 200 tests, each up to 32 KiB; written-out values in a test may weigh up to 100,000 items (200,000 across a whole row), sets and dicts may hash up to 500 items total across nested tuples/frozensets and integer words, and whole numbers may hold up to 65,536 bits; a test past any bound stops the run like a test in another form. The code runs in an empty temporary folder that is deleted afterwards, and gets none of your environment variables except `PATH`. When Actuator runs as the administrator account (root), the code runs as the unprivileged account `nobody` (user 65534), because the limit on new programs does not bind root; Python's folders must then be readable by `nobody`, and where one is not, the run stops and names it. Where any of this cannot be set up, the run stops before any model is downloaded or loaded, with a message, rather than run the code without it. On Windows only the time limit applies, and programs the code starts are not stopped.

**What the code can reach (local fallback mode).** When Docker (or its Python image) is unavailable under default `isolation="auto"`, `env:python-exec` emits a one-time warning to stderr and falls back to running locally with your user account's permissions. In local mode, a plain `import actuator` fails in the child process while installed third-party packages (such as `numpy` and `yaml`) remain importable; however, because the OS process still runs as your user account, it can read, change or delete anything you can: your files, saved tokens, your dataset, and Actuator's own installed files. It can use the network, ask programs that are already running to start others for it, and stop your other programs, including the training run. A file it changes takes effect wherever that file is loaded next: in every later run, and in the running one when the run first loads that file afterwards (a run first loads part of PyTorch when it saves a checkpoint). When Actuator runs as root, the code runs as the account `nobody` (user 65534), which other programs on the computer share: it can do what that account can, and stop or signal any program running as `nobody`. Use local mode only with models and data you trust; for untrusted code, require Docker isolation below or use a Docker task set (`harbor:`).

**Docker isolation (automatic when available; fail-closed on demand).** By default (`isolation="auto"`), Actuator probes once whether Docker is running and the Python image (`ACTUATOR_PYTHON_EXEC_DOCKER_IMAGE`, default `python:3.12-slim`) is pulled locally, and automatically executes scored solutions inside a locked-down container when ready. To **require** Docker isolation and refuse local fallback (fail-closed), set `ACTUATOR_PYTHON_EXEC_DOCKER=1` on the CLI or pass `isolation="docker"` to `PythonExecEnvironment` / `run_python_tests` (pass `isolation="local"` or `ACTUATOR_PYTHON_EXEC_DOCKER=local` to choose local mode explicitly without probing Docker):

```bash
ACTUATOR_PYTHON_EXEC_DOCKER=1 actuator train env:python-exec \
  --model Qwen/Qwen3-4B --low-memory --out runs/python-agent-docker
```

In Docker mode, each scored solution runs inside a fresh disposable container (`docker run --rm --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges:true --user 65534:65534 --pids-limit=32 --memory=512m --memory-swap=512m`) with a small `noexec,nosuid` `/tmp` tmpfs and **no host file mounts** (job input travels over stdin and plain-data results return over a bounded stdout channel; timed-out containers are forcibly removed with `docker rm -f`). When Docker isolation is explicitly requested and unavailable, Actuator **refuses loudly** and never falls back to local execution.

---

## 5. OpenEnv (`openenv:`), Verifiers (`vf:`), Harbor (`harbor:`) & External Agents

### OpenEnv Protocol Client (`openenv:`)

Actuator speaks the OpenEnv wire protocol natively (`websockets` + `httpx`, via `[openenv]` or `[rl]`) with zero `gradio`, `fastmcp`, or `openenv` package dependencies — supporting persistent `/ws` sessions, HTTP `/mcp` JSON-RPC 2.0 tool calls, REST Task API splits, and optional local Docker launch:

```bash
# Hugging Face Space, local HTTP/WS server, or Docker image
actuator train openenv:https://openenv-coding-env.hf.space --model Qwen/Qwen3-4B --low-memory --out runs/openenv-agent
actuator train openenv:http://127.0.0.1:8000?split=train --model Qwen/Qwen3-4B --low-memory --out runs/openenv-local
actuator train openenv:docker://registry.hf.space/openenv-coding-env:latest --model Qwen/Qwen3-4B --low-memory --out runs/openenv-docker
```

- An episode where the model never calls a tool scores `0.0` (a legitimate model failure), whereas transport drops or server capacity limits surface loudly as unscored (`NaN`) or a capacity refusal rather than silent zeroes.
- If a remote server exposes no enumerable task split, held-out evaluation runs fixed-seed pre/post rollouts and notes this in the plan.
- See [rl/grpo-openenv-agent.yaml](../recipes/catalog/rl/grpo-openenv-agent.yaml).

### Prime Intellect `verifiers` Environments (`vf:`)

Actuator loads `verifiers` (`>=0.5.0,<0.6`) single-turn and multi-turn environments (`SingleAgentEnv`, `SubprocessConfig`/`DockerConfig`) via the `vf:` prefix:

```bash
actuator train vf:math-python --model Qwen/Qwen3-8B --gpus 2 --out runs/vf-math-python
```

Dropped rollouts (`trace.dropped`) map cleanly to unscored (`NaN`), never silently penalized as `0.0`. Multi-GPU `vllm_mode: async` requires 16-bit weights (`bf16`/`fp16`). See [rl/grpo-verifiers-env.yaml](../recipes/catalog/rl/grpo-verifiers-env.yaml).

### Harbor Docker Container Sandboxes (`harbor:`)

Train software-engineering agents inside isolated Docker containers rewarded by each task's own test suite using the direct `harbor` package (`pip install "actuator-train[cuda,rl,harbor]"`):

```bash
actuator train harbor:terminal-bench-sample --model Qwen/Qwen3-8B --gpus 2 --out runs/harbor-agent
```

Before running each task's verifier, Actuator scrubs planted hooks (such as `conftest.py`, `sitecustomize.py`, `.pth`, and git hooks) inside the task workspace and guarantees container teardown on normal exit, `Ctrl-C`, or `SIGTERM`. See [rl/grpo-harbor-coding-agent.yaml](../recipes/catalog/rl/grpo-harbor-coding-agent.yaml).

### External Agent Exact-Token Proxy (`transform.external_agent`)

Train your own external coding agent (such as `mini-swe-agent` or a custom script) directly on a folder of `task.md` tasks (each with `verifier/test.sh`):

```yaml
transform:
  kind: grpo
  external_agent:
    tasks: example:agent-tasks            # or path/to/your/task-md-folder
    command: python -m actuator.examples.simple_agent
    timeout: 120
```

Each episode runs your agent command inside a bubblewrap sandbox (Linux) with `OPENAI_BASE_URL` and `OPENAI_API_KEY` pointed at Actuator's loopback exact-token proxy in front of the run's async vLLM server (`2+ GPUs`, `bf16`, `vllm_mode: async`). The proxy captures engine-native `prompt_token_ids`, `completion_token_ids`, and per-token logprobs, validates prefix extension across turns, scrubs planted hooks before `verifier/test.sh` runs, and writes finished episodes to `<run>/rollouts.jsonl` (`benchflow.rollout-stream.v1`). See [rl/grpo-external-agent-proxy.yaml](../recipes/catalog/rl/grpo-external-agent-proxy.yaml).

On this route the model itself is the agent: it runs shell commands in the container through TRL's own tool loop. To train a model for an existing agent harness instead (**Pi**, **OpenCode**, **Hermes** or **Codex**, which runs the tool loop itself), add `--harness NAME`; to improve the harness's instructions and skills with the model unchanged, or both in turns, see the [Agent Harnesses guide](harness.md). That route runs on **Linux with Docker 28 or newer** in an isolated offline relay sandbox (no internet or host access; cleanly refused on macOS and Windows in this release), screens tasks with verifier hygiene (including a bundled pre-screened seed pack for the default task set), and ends with a paired Verdict on held-back tasks.

---

## 6. Pre-Flight Integrity Checks & Difficulty-Band Filtering

### Check an Environment Before Spending GPU Time (`actuator env check`)

```bash
actuator env check env:python-exec --data train.jsonl --eval-data eval.jsonl
```

Runs four pre-flight controls before any weights download (also available inline in YAML via `pre_flight.check_env: true`):

1. **Oracle check:** reference answers must score `1.0`.
2. **Empty check:** empty/placeholder answers must score `0.0`.
3. **Cheating probes (`--probes`, on by default):** tests `look`, `shadow-import`, and `write-reward` exploits against the scorer (`0.0` required; marked `NotApplicable` honestly on remote servers).
4. **Train/eval leakage check:** when both `--data` and `--eval-data` are given, flags held-back items with high 8-gram overlap against training rows.

Exits `0` (`Passed` or `Partly checked`) or `2` (`Can be gamed` or `Broken`).

### Difficulty-Band Prompt Filtering (`actuator data filter` & `pre_flight.filter_pass_rate`)

GRPO learns nothing from prompts the base model already solves 100% of the time or never solves (0%):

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

Pass `--env SPEC` to score through an environment or `--use-vllm` (with optional `--vllm-url`) for faster sampling. The sibling `<out>.filter.json` records `model_id`, `max_length`, `enable_thinking`, and the pass-count histogram; pre-run compatibility checks warn if you later train on a filtered file using a different base model or truncation budget. To filter automatically as a pre-flight stage inside a recipe, set `pre_flight.filter_pass_rate: [0.125, 0.875]` and `pre_flight.filter_samples: 8`.

---

## 7. Rewards, Composable Combinators & Deny-Only Veto Rubrics

Actuator supports four composable reward sources (combine multiple with `name1=0.7,name2=0.3`):

1. **Built-in / TRL verifiers:** `trl:accuracy_reward` (`math-verify`), `format-invariants`.
2. **Environment rewards:** Automatic when using `env:*`, `openenv:*`, `vf:*`, `harbor:*` (with or without `--harness`), or `transform.external_agent`.
3. **First-class LLM-as-a-Judge (`judge:` / `rubric:`):** Works with any OpenAI-compatible endpoint — local vLLM, local Ollama, or a cloud API key (`OPENAI_BASE_URL` / `OPENAI_API_KEY`) — with async retries, structured multi-criteria `RubricJudge` parsing, and token/cost accounting:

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

To prevent reward hacking when pairing unit tests with an AI judge, set `transform.rubric_mode: veto` (`--rubric-mode veto`) with a `reward_combinator` (`gate`, `sequential`, or `weighted_sum`):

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

A solution that fails the deterministic check scores `0.0` without calling the judge; a passing solution is reviewed by the judge, which can lower or zero its score (blocking shortcuts) and can **never** raise it above what the deterministic check awarded. Pre-run compatibility checks refuse `rubric_mode: veto` unless a deterministic verifier is present. See [rl/grpo-coding-judge-veto.yaml](../recipes/catalog/rl/grpo-coding-judge-veto.yaml).

---

## 8. Shortcut Watch, Integrity Audit & Zero-GPU `--regrade`

- **Online shortcut watch:** Both single-GPU and async GRPO trainers monitor scored training answers for sudden pass-rate spikes, ultra-short passing answers, and zero-diff passes, logging warnings in the run console and sealing summaries into `receipt.json`.
- **Post-eval integrity audit (`eval.integrity_audit: true`):** Audits held-out trajectories for planted hooks, reward-file writes, test tampering, ultra-short passes, and zero-diff passes, sealing `Checked`, `VectorExposed`, or `AgentViolation` into `receipt.json` (surfaced in `actuator explain` and the Studio Verdict).
- **Zero-GPU re-scoring (`actuator eval RUN --regrade`):** Held-out generations are saved with the run so you can re-score both original and trained answers under a stricter verifier, a new rubric, or a subgroup column without loading any model or touching a GPU:

```bash
actuator eval runs/my-rl-run --regrade --verifier env:math-verify --group-col eval_name
```

Per-subgroup paired statistics (`eval_name` by default) are printed alongside the overall Verdict and recorded in the report.

---

## 9. Optional RL Stability & KL Control

Enable Actuator's optional ML-native RL controls in YAML to stabilize long GRPO runs and prevent policy drift:

```yaml
control:
  safety:
    nan_guard: true                 # halts / recovers on non-finite loss or grad spikes
    zclip: true                     # adaptive ZClip gradient clipping
  adaptive_kl:
    target: 0.05                    # keeps live KL divergence near target via multiplicative beta control
    factor: 1.25
    bounds: [0.005, 0.3]
```

(Zero-advantage row dropping is built directly into `ActuatorGRPOTrainer`, and `AdvRangeGate` dynamic oversampling is built into `AsyncAgenticGRPOTrainer` — no separate `control:` block is needed for them.)

For full RL examples, see [recipes/catalog/rl/](../recipes/catalog/README.md#reinforcement-learning--agentic-training-rl) and Notebooks [07](../notebooks/07-grpo-reasoning-gsm8k.ipynb) and [08](../notebooks/08-grpo-tool-calling.ipynb).

---

## 10. Alternative: Backpropagation-Free Evolution Strategies (`--goal es`)

Want to train **full-parameter 7B models on a single 24 GB GPU**, run native RL on **Apple Silicon MLX**, or optimize black-box and sparse rewards without policy-gradient reward hacking? Actuator also includes **Evolution Strategies** (`--goal es` / `transform.kind: es`), which shares the exact same `env:*`, `vf:*`, `harbor:`, `judge:`, and `FILE.py:FUNCTION` reward ecosystem as GRPO:

- **Choose GRPO** for fast single-GPU LoRA/QLoRA RL and dense token-level credit assignment.
- **Choose Evolution Strategies** when you want inference-only VRAM (full-parameter RL with no backward pass or GPU optimizer states), near-linear zero-Ray multi-GPU scaling, or stronger resistance to reward hacking.

See the [Evolution Strategies Guide](es.md) and starter recipes in [recipes/catalog/rl/es-math-7b-24gb.yaml](../recipes/catalog/rl/es-math-7b-24gb.yaml), [es-countdown-3b.yaml](../recipes/catalog/rl/es-countdown-3b.yaml), and [es-mac-mlx-4b.yaml](../recipes/catalog/rl/es-mac-mlx-4b.yaml).

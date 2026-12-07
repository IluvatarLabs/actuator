# Reinforcement Learning & Agentic Training

Train reasoning, coding, and multi-turn tool-using models on **one GPU with 4-bit QLoRA** or scale across **multiple GPUs with decoupled asynchronous rollouts** — no hosted accounts required.

Install the RL extra first:

```bash
pip install "actuator-train[cuda,rl] @ git+https://github.com/IluvatarLabs/actuator.git"
```

---

## 1. Two RL Execution Paths (Automatic by GPU Count)

| Setup | Command | Architecture |
| --- | --- | --- |
| **1 GPU (`--gpus 1`)** | `actuator train trl-lib/DeepMath-103K --reward trl:accuracy_reward` | **Single-GPU `ActuatorGRPOTrainer`**: zero-advantage group dropping, skipped redundant old-policy forwards, and chunked fp32 LoRA fold into colocated vLLM for bf16 LoRA (4-bit QLoRA uses native `transformers` generation unless `vllm-bnb-plugin` is installed). Fits 4B–8B QLoRA on a single 15–24 GB card. |
| **2+ GPUs (`--gpus 2` or `--vllm-mode async`)** *(experimental)* | `actuator train vf:math-python --gpus 2` | **Decoupled Async Rollout Orchestrator** *(experimental — unit-tested; not yet multi-GPU end-to-end live-verified)*: dedicated vLLM inference GPU(s) + concurrent `asyncio` multi-turn rollout pool + `AdvRangeGate` dynamic oversampling + token-level trajectory stitching ↔ DDP/FSDP2 trainer with clipped importance-sampling correction. Requires bf16/fp16 weights (not 4-bit `nf4`). |

---

## 2. Quick Start: Math Reasoning on One GPU

GRPO is selected automatically whenever your dataset is prompt-only (such as `trl-lib/DeepMath-103K`, or GSM8K mapped with `--columns question=prompt,answer=answer`) or when you pass an RL environment (`env:`, `vf:`, `harbor:`) — there is no `--goal grpo` flag.

```bash
actuator train trl-lib/DeepMath-103K \
  --model Qwen/Qwen3-4B \
  --reward trl:accuracy_reward \
  --max-length 2048 \
  --no-enable-thinking \
  --low-memory \
  --out runs/qwen3-4b-math
```

Or run on GSM8K directly using Actuator's built-in `env:math-verify` scorer (which parses `#### <answer>` solutions cleanly):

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

Actuator evaluates the untouched base model and the RL-trained model on held-out math problems using an exact paired **McNemar Verdict** alongside greedy generation health checks.

---

## 3. Built-In Starter RL Environments (Zero Config)

Start training agents immediately without writing environment glue:

| Environment | Description |
| --- | --- |
| `env:math-verify` | Exact symbolic and numeric math reasoning verified with `math-verify` |
| `env:python-exec` | Runs the model's Python in a separate local process with your account's permissions by default (or inside an isolated Docker container when opt-in Docker isolation is enabled), and rewards the fraction of each task's tests it passes. Local mode can read, change or delete your files, Actuator's included (see below): use local mode only with models and data you trust, or enable Docker isolation / `harbor:` for untrusted code |
| `env:json-schema` | Strict JSON validity and recursive JSON Schema conformance |
| `env:tool-call` | Multi-turn calculator, search, and KV-store function calling |
| `env:sql-exec` | In-memory SQLite query generation verified against real query results |
| `env:format-follow` | Verifiable structural and instruction-following constraints (IFEval-style) |
| `env:context-compaction` | Multi-turn streaming memory and session-archive compaction under a strict token budget |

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

**What the code can reach (default local mode).** By default, `env:python-exec` runs locally with your user account's permissions, so it can read, change or delete anything you can: your files, saved tokens, your dataset, and Actuator's own installed files. It can import Actuator itself and read the built-in tasks' expected answers, so on the built-in tasks a model can score well by looking the answers up instead of solving them; your own rows' tests are in your dataset file, which it can read too. It can use the network, ask programs that are already running to start others for it, and stop your other programs, including the training run. A file it changes takes effect wherever that file is loaded next: in every later run, and in the running one when the run first loads that file afterwards (a run first loads part of PyTorch when it saves a checkpoint). That way it can change how later answers are scored, or run anything as you. When Actuator runs as root, the code runs as the account `nobody` (user 65534), which other programs on the computer share: it can do what that account can, and stop or signal any program running as `nobody`. Use local mode only with models and data you trust; for untrusted code, enable optional Docker isolation below or use a Docker task set (`harbor:`).

**Optional Docker isolation.** Off by default. Set `ACTUATOR_PYTHON_EXEC_DOCKER=1` (and optionally `ACTUATOR_PYTHON_EXEC_DOCKER_IMAGE`, default `python:3.12-slim`) when running from the CLI, or pass `isolation="docker"` to `PythonExecEnvironment` / `run_python_tests`:

```bash
ACTUATOR_PYTHON_EXEC_DOCKER=1 actuator train env:python-exec \
  --model Qwen/Qwen3-4B --low-memory --out runs/python-agent-docker
```

When enabled, each scored solution runs inside a fresh disposable container (`docker run --rm --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges:true --user 65534:65534 --pids-limit=32 --memory=512m --memory-swap=512m`) with a small `noexec,nosuid` `/tmp` tmpfs and **no host file mounts** (job input travels over stdin and plain-data results return over a bounded stdout channel; timed-out containers are forcibly removed with `docker rm -f`). Because the container holds neither your host files nor Actuator's source tree, the code cannot reach your files, the network, or the built-in tasks' expected answers. If Docker isolation is requested and Docker is not installed, the daemon is unreachable, or the container image cannot start, Actuator **refuses loudly** and never falls back to local execution. Use opt-in Docker isolation for single-file assert-line coding tasks; use `harbor:` (below) for full multi-file repository task sets that ship their own container images and test suites.

---

## 4. Prime Intellect `verifiers` Environments (`vf:`) *(Experimental)*

> **Status:** `vf:` loading (both `verifiers` v1 `Taskset`/`Task` and v0 `Rubric`/`Env`) and multi-GPU `AsyncAgenticGRPOTrainer` are **experimental** — unit-tested against upstream `verifiers` APIs, with multi-GPU async rollout runs not yet end-to-end live-verified at scale. Multi-GPU `vllm_mode: async` requires full-precision LoRA/weights (not 4-bit `nf4`), and container-backed `verifiers` tasks that require an external `Runtime` need `verifiers`' own runtime harness.

Actuator loads `verifiers`-compatible single-turn and multi-turn environments via the `vf:` prefix:

```bash
actuator train vf:math-python --model Qwen/Qwen3-8B --gpus 2 --out runs/vf-math-python
```

Under the hood, Actuator's async rollout orchestrator runs concurrent `asyncio` episodes against your vLLM inference worker, stitches token IDs and logprobs directly (preventing re-tokenization drift across tool turns), filters zero-variance prompt groups via `AdvRangeGate`, and synchronizes updated weights to vLLM asynchronously.

See [rl/grpo-verifiers-env.yaml](../recipes/catalog/rl/grpo-verifiers-env.yaml).

---

## 5. Harbor Docker Container Sandboxes (`harbor:`) *(Experimental)*

> **Status:** `harbor:` container sandboxes are **experimental** and require Docker plus the `[harbor]` extra. Harbor runs use per-batch container episodes (`vllm_mode: colocate` or `transformers` generation on bf16/QLoRA, or explicit `vllm_mode: async` with bf16 weights on 2+ GPUs).

Train software-engineering agents inside real Docker containers rewarded by each task's own test suite:

```bash
pip install "actuator-train[cuda,rl,harbor] @ git+https://github.com/IluvatarLabs/actuator.git"
actuator train harbor:terminal-bench-sample --model Qwen/Qwen3-8B --gpus 2 --out runs/harbor-agent
```

Container timeouts and transient failures are isolated per episode so a single bad container never crashes a multi-hour run. See [rl/grpo-harbor-coding-agent.yaml](../recipes/catalog/rl/grpo-harbor-coding-agent.yaml).

---

## 6. Rewards: Verifiers, Custom Python & LLM-as-a-Judge

Actuator supports four composable reward sources (combine multiple with `name1=0.7,name2=0.3`):

1. **Built-in / TRL verifiers:** `verifier:multidoc` (stdlib deterministic multi-doc verifier across `exact`, `numeric`, `set_diff`, `choice`, `policy`, and `unanswerable` modes), `trl:accuracy_reward` (`math-verify`), `format-invariants`.
2. **Environment rewards:** Automatic when using `env:*`, `vf:*`, or `harbor:*`.
3. **First-class LLM-as-a-Judge (`judge:`):** Works with any OpenAI-compatible endpoint — local vLLM, local Ollama, or a cloud API key (`OPENAI_BASE_URL` / `OPENAI_API_KEY`) — with async retries, structured rubric parsing, and token/cost accounting:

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

```bash
actuator train prompts.jsonl --reward rewards.py:concise_json_reward
```

---

## 7. Optional RL Stability & KL Control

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

## 8. Multi-Turn Context-Compaction RL (`grpo-context-compaction`)

Train models to archive, search, and compact long streaming conversations under a bounded context window using the built-in `env:context-compaction` environment and [recipes/catalog/rl/grpo-context-compaction.yaml](../recipes/catalog/rl/grpo-context-compaction.yaml):

```bash
# Allocates 1 trainer GPU + 1 dedicated vLLM rollout GPU (2 GPUs total for vllm_mode: async)
actuator run recipes/catalog/rl/grpo-context-compaction.yaml --gpus 1
```

Key toggles you can customize in a fetched copy (`actuator recipes fetch rl/grpo-context-compaction --out my-compaction.yaml`):

- `trainer_args.vllm_gpu_memory_utilization`: Fraction of vLLM GPU memory reserved for model weights and KV cache (finite value in `(0, 1]`, for example `0.8` or `0.85`).
- `training.use_liger_kernel`: Toggle Liger Triton kernels on or off (`true` by default in the catalog recipe; set `false` for stock PyTorch layers).
- `engine_args.fast_qsa`: Enabled by default (`true`) on `training.engine: actuator` for QSA sparse-attention models; set `false` to opt out cleanly.

---

## 9. Multi-Document Long-Context RLVR (`grpo-long-context-rlvr`)

Train models on long-context multi-document reasoning with deterministic Python verification, unbiased Dr.GRPO advantages, asymmetric DAPO clipping (`0.2 / 0.28`), Adaptive KL steering, and MoE memory optimizations via [recipes/catalog/rl/grpo-long-context-rlvr.yaml](../recipes/catalog/rl/grpo-long-context-rlvr.yaml):

```bash
# Fetch and customize for your dataset
actuator recipes fetch rl/grpo-long-context-rlvr --out my-rlvr.yaml

# Run (allocates 1 trainer GPU + 1 dedicated vLLM rollout GPU for vllm_mode: async)
actuator run my-rlvr.yaml --gpus 1
```

### Deterministic Multi-Doc Verifier (`verifier:multidoc`)

`verifier:multidoc` is a zero-dependency stdlib reward function (`actuator.probes.verifiers.multidoc`) that strips `<think>...</think>` scratchpad traces, extracts the single committed final answer (`<answer>...</answer>` or final committed line), rejects hedging/shotgunning, and grades deterministically across six modes:

| `scoring_mode` | What It Verifies |
| --- | --- |
| `exact` (alias `entity_aliases`) | Normalized entity/date/number exact match against `gold_answer` and `answer_aliases` |
| `numeric` | Scale-aware numeric equivalence (`thousand`/`million`/`billion`/`trillion`, `%`, `pp`, `bps`, currency, LaTeX, accounting negatives, number words) with optional strict unit and `decimal_places` enforcement |
| `set_diff` (alias `list`) | Exact set equality plus `ordered_asc`, `ordered_desc`, `ordered_exact`, or `unordered` ordering with honorific/article normalization |
| `choice` (alias `mcqa_letter`) | Single-option `A`/`B`/`C`/`D` selection with optional option-text consistency verification |
| `policy` | Binary `YES`/`NO` polarity, exact calendar date, and optional governing section/clause citation |
| `unanswerable` | Abstention (`INSUFFICIENT_INFO` or explicit abstention phrase) without hedged numeric or distractor guesses |

### Full Long-Context RL Toggle Reference

Every lever in `rl/grpo-long-context-rlvr` can be tuned independently in YAML or via CLI overrides:

- `engine_args.fast_qsa`: Chunked QSA indexer + indexed sparse attention (`true` by default on `engine: actuator`; `false` reverts to stock attention).
- `training.experts_in_4bit`: Hold frozen stacked 3D MoE expert weights in 4-bit NF4 while keeping adapted linear layers in full BF16 (`true` / `false` / `null`; requires `training.use_vllm: false`).
- `training.moe_chunk_size`: Sequence chunk size for sparse MoE MLP blocks (set e.g. `16384` on sparse MoE models; `0` disables).
- `training.ple_cpu_offload`: Keep large frozen per-layer / n-gram embedding tables in host CPU RAM (`false` default; set `true` on architectures declaring `ple_layer_ids`).
- `trainer_args.num_generations`: RL group size per prompt (for example `4` or `8`).
- `trainer_args.vllm_max_model_length`: Maximum prompt + completion context length served by vLLM (for example `16384`–`65536`).
- `trainer_args.loss_type`: Loss objective (`dr_grpo` for unbiased zero-std-division Dr.GRPO advantages, or `dapo` / `grpo` / `bnpo` / `cispo`).
- `trainer_args.epsilon` & `trainer_args.epsilon_high`: Asymmetric DAPO clip bounds (`0.2` / `0.28`), honored natively in both colocated and `vllm_mode: async` GRPO.
- `control.adaptive_kl`: Target KL divergence (`target`), multiplicative `factor`, and `[min, max]` `bounds` — steers live `trainer.beta` from logged `kl` / `async/kl` metrics.
- Post-training 24 GB long-context inference & evaluation: call `actuator.enable_open_dbsa(model, actuator.OpenDBSAConfig.preset("balanced"))` (Open-DBSA is inference/no-grad evaluation only).

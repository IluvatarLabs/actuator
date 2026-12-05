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

Start training agents immediately without writing environment glue or provisioning sandboxes:

| Environment | Description |
| --- | --- |
| `env:math-verify` | Exact symbolic and numeric math reasoning verified with `math-verify` |
| `env:python-exec` | Sandboxed Python code execution against hidden unit tests |
| `env:json-schema` | Strict JSON validity and recursive JSON Schema conformance |
| `env:tool-call` | Multi-turn calculator, search, and KV-store function calling |
| `env:sql-exec` | In-memory SQLite query generation verified against real query results |
| `env:format-follow` | Verifiable structural and instruction-following constraints (IFEval-style) |

Run any built-in environment directly:

```bash
actuator train env:python-exec --model Qwen/Qwen3-4B --low-memory --out runs/python-agent
```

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

1. **Built-in / TRL verifiers:** `trl:accuracy_reward` (`math-verify`), `format-invariants`.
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

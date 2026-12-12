# Evolution Strategies (ES)

Train full-parameter or LoRA models with **backpropagation-free, inference-memory reinforcement learning** (`--goal es` / `transform.kind: es`) — on a single 24 GB GPU, across multiple GPUs with zero distributed cluster setup, or natively on Apple Silicon via MLX.

Instead of backpropagating token-level policy gradients through activations and optimizer states, Evolution Strategies perturbs model parameters using reproducible Gaussian noise seeds, evaluates each perturbed candidate with forward-only rollouts against any Actuator reward or verifier, and updates the weights in the reward-weighted perturbation direction.

---

## 1. Evolution Strategies vs. GRPO

Both methods optimize a model directly from rewards (`env:*`, `vf:*`, `harbor:`, `judge:`, `trl:*`, or custom Python functions). Pick the one that fits your hardware and reward structure:

| Axis | Evolution Strategies (`--goal es`) | GRPO (`transform.kind: grpo`) |
| --- | --- | --- |
| **Peak VRAM** | **Inference-only footprint.** No backward pass, no activation cache, no GPU optimizer states — full-parameter 7B fits on a single 24 GB GPU. | Stores activations, gradients, and optimizer states (full-parameter 7B typically needs 80 GB+ or multi-GPU FSDP2; single-card 24 GB runs use LoRA / 4-bit QLoRA). |
| **Backpropagation** | **None (forward-only).** Works cleanly with non-differentiable, black-box, multi-step, or sparse episode rewards. | Requires differentiable token log-probabilities and per-token policy gradient backprop. |
| **Reward hacking resistance** | **Strong.** Evaluates full-parameter candidates at the trajectory level rather than pushing individual token logits; less prone to length gaming and KL collapse without needing a separate reference model. | Sensitive to learning rate, KL beta, and reward shaping; long runs often need KL anchoring (`control.adaptive_kl`) and zero-advantage filtering. |
| **Wall-clock on 1 GPU** | **Slower per update** — each step evaluates `population_size` forward rollout passes across the batch. | **Faster per update** on 1 GPU when gradients are informative and LoRA fits your task. |
| **Multi-GPU scaling** | **Near-linear, zero gradient sync.** Workers pull candidate seeds dynamically and return only scalar rewards — no Ray cluster and no all-reduce bottleneck. | Scales via DDP/FSDP2 or decoupled async vLLM workers (`--vllm-mode async`). |
| **Best use cases** | Full-parameter RL on 16–24 GB GPUs; native Apple Silicon MLX RL; sparse/symbolic reasoning tasks (math, Countdown, verifiers) where GRPO destabilizes or hacks the reward; multi-GPU rollout throughput. | Fast single-GPU LoRA/QLoRA RL; dense token-credit reasoning and agentic tool trajectories where gradient updates converge in fewer rollouts. |

See [Reinforcement Learning & Agentic Training](rl.md) for GRPO, built-in starter environments, and reward specifications.

---

## 2. Quickstart CLI Commands

Install the CUDA RL extra (or the Apple Silicon MLX extra on macOS):

```bash
# NVIDIA CUDA (PyTorch / vLLM rollouts)
pip install "actuator-train[cuda,rl]"

# Apple Silicon Mac (native MLX rollouts)
pip install "actuator-train[mlx]"
```

### Full-Parameter 7B ES on a Single 24 GB GPU

```bash
actuator train env:math-verify \
  --model Qwen/Qwen2.5-7B-Instruct \
  --goal es \
  --es-population 30 \
  --es-batch-size 64 \
  --steps 100 \
  --export merged \
  --out runs/es-math-7b
```

### Multi-GPU Parallel ES (Zero Ray Setup)

Add `--gpus N` to fan out candidate rollouts across all available GPUs automatically. Workers communicate only integer seeds and scalar rewards:

```bash
actuator train env:math-verify \
  --model Qwen/Qwen2.5-7B-Instruct \
  --goal es \
  --gpus 2 \
  --es-population 30 \
  --steps 100 \
  --export merged \
  --out runs/es-math-7b-2gpu
```

### 4-Bit LoRA-ES on an 8–16 GB GPU

When VRAM is too tight for 16-bit full weights, switch perturbation space to LoRA adapters (`--es-lora`) alongside `--low-memory` (4-bit NF4 base weights):

```bash
actuator train env:math-verify \
  --model Qwen/Qwen3-4B \
  --goal es \
  --low-memory \
  --es-lora \
  --es-population 24 \
  --es-batch-size 32 \
  --steps 100 \
  --out runs/es-lora-4b
```

### Native Apple Silicon MLX ES

Run backpropagation-free full-parameter ES directly on Apple Silicon unified memory:

```bash
actuator train env:math-verify \
  --model Qwen/Qwen3-4B \
  --goal es \
  --engine mlx \
  --es-backend mlx \
  --es-master-weights native_inplace \
  --es-population 16 \
  --es-batch-size 32 \
  --es-max-tokens 512 \
  --steps 50 \
  --export merged \
  --out runs/es-mac-mlx-4b
```

### Run a Preconfigured Catalog Recipe

Every starter ES recipe validates cleanly with `--dry-run` before loading weights:

```bash
actuator run recipes/catalog/rl/es-math-7b-24gb.yaml --dry-run
actuator run recipes/catalog/rl/es-math-7b-24gb.yaml
```

| Recipe | Model | Hardware | Highlights |
| --- | --- | --- | --- |
| [rl/es-math-7b-24gb.yaml](../recipes/catalog/rl/es-math-7b-24gb.yaml) | `Qwen/Qwen2.5-7B-Instruct` | 1x 24 GB+ CUDA GPU (or multi-GPU) | Full-parameter 7B ES with `fp32_cpu` master weights and `env:math-verify` |
| [rl/es-countdown-3b.yaml](../recipes/catalog/rl/es-countdown-3b.yaml) | `Qwen/Qwen2.5-3B-Instruct` | 1x 12–24 GB CUDA GPU | Fast symbolic/math reasoning (`batch_size: 128`, easy to swap custom Countdown reward) |
| [rl/es-mac-mlx-4b.yaml](../recipes/catalog/rl/es-mac-mlx-4b.yaml) | `Qwen/Qwen3-4B` | Apple Silicon Mac (16 GB+ unified) | Native `mlx` full-parameter ES with `native_inplace` master weights |

---

## 3. How Actuator Improves on Vanilla ES

Naive textbook ES implementations for LLMs break down on precision drift, correlated noise, and cluster overhead. Actuator addresses each directly:

- **Zero-drift FP32 CPU master weights (`fp32_cpu`) & stochastic rounding (`bf16_cpu_sr`):** Perturbing BF16 weights in place (`W + sigma * eps` followed by `W - sigma * eps`) accumulates rounding error every candidate, and small step updates (`alpha * z * eps`) get truncated to zero in BF16. By default Actuator maintains an exact FP32 master copy in host RAM (`fp32_cpu`), applies exact FP32 updates, and casts clean BF16 weights to the GPU — eliminating rounding drift while keeping GPU VRAM strictly inference-sized. On memory-constrained hosts, `bf16_cpu_sr` keeps a model-dtype CPU master copy with unbiased BF16 stochastic rounding, and `native_inplace` updates weights directly on unified-memory Apple Silicon.
- **Independent per-parameter seeding (`noise_mode: iid`):** Reusing one seed per candidate causes tensors of identical shape across transformer layers to receive correlated noise. Actuator derives a unique deterministic seed per `(step, candidate, parameter_index)` by default so every weight matrix receives independent Gaussian perturbations.
- **Antithetic mirrored pairs (`antithetic: true`):** Each sampled noise vector is evaluated in both directions (`+eps` and `-eps`), cutting gradient-estimator variance in half for the same number of forward rollouts.
- **Zero-Ray dynamic multi-GPU workers:** Passing `--gpus N` launches native worker processes that pull candidate seeds dynamically as GPUs finish rollouts — no Ray cluster, no distributed tensor sync, and automatic load balancing when rollout lengths vary across candidates.
- **Full Actuator reward & Verdict compatibility:** Plug in any built-in environment (`env:math-verify`, `env:python-exec`, `env:json-schema`, `env:sql-exec`, `env:tool-call`, `env:format-follow`), external `vf:` / `harbor:` environments, `judge:` LLM-as-a-judge rubrics, or custom `FILE.py:FUNCTION` Python rewards. Runs include rolling checkpoints (`actuator resume`) and Actuator's paired before/after **Verdict** (held-out McNemar accuracy + greedy sanity checks).

---

## 4. YAML & CLI Reference

### Complete YAML Example

```yaml
run:
  id: es-math-7b-24gb
  seed: 42

model: Qwen/Qwen2.5-7B-Instruct

transform:
  kind: es
  environment: env:math-verify   # or dataset: prompts.jsonl + reward: rewards.py:score_fn
  es:
    population_size: 30
    sigma: 0.001
    alpha: 0.0005
    antithetic: true
    reward_shaping: z_score
    noise_mode: iid
    param_space: full
    master_weights: fp32_cpu
    rollout_backend: auto
    batch_size: 64
    max_new_tokens: 1024
    temperature: 0.0

budget:
  steps: 100

training:
  engine: actuator               # actuator | trl | mlx
  save_steps: 25
  save_total_limit: 2

eval:
  mode: fast
  strict_gate: false

export:
  format: merged                 # merged (default for full-param) | adapter (for param_space: lora)

report: runs/es-math-7b-24gb/
```

### `transform.es.*` Fields & `--es-*` CLI Flags

| YAML Field (`transform.es.*`) | CLI Flag | Default | Values & Behavior |
| --- | --- | --- | --- |
| `population_size` | `--es-population` | `30` | Candidates evaluated per ES step. Must be even when `antithetic: true` (for example, `30` = 15 mirrored `+/-` pairs). |
| `sigma` | `--es-sigma` | `0.001` | Standard deviation of Gaussian weight perturbations (`W +/- sigma * eps`). |
| `alpha` | `--es-alpha` | `sigma / 2` (`0.0005`) | ES update step size (outer learning rate applied to the reward-weighted noise sum). |
| `antithetic` | `--es-no-antithetic` | `true` | Evaluate mirrored `+eps` and `-eps` pairs to reduce estimator variance (pass `--es-no-antithetic` to disable). |
| `reward_shaping` | `--es-reward-shaping` | `z_score` | `z_score` (standardize candidate rewards to zero mean, unit variance) or `centered_rank` (rank-based shaping for outlier immunity). |
| `noise_mode` | *(YAML)* | `iid` | `iid` (independent seed per parameter tensor — recommended) or `layer_shared` (single candidate seed across tensors). |
| `param_space` | `--es-lora` | `full` | `full` (default: perturb all model weights across `torch`, `vllm`, or `mlx`) or `lora` (`--es-lora`: perturb LoRA adapter weights only; PyTorch backend `torch`/`auto` on CUDA/CPU, including 4-bit `nf4` base weights on CUDA). |
| `master_weights` | `--es-master-weights` | `fp32_cpu` | `fp32_cpu` (zero-drift FP32 master in host RAM), `bf16_cpu_sr` (model-dtype CPU master + unbiased stochastic rounding), or `native_inplace` (in-place updates, ideal for 16 GB Apple Silicon unified memory). |
| `rollout_backend` | `--es-backend` | `auto` | `auto` (selects fastest supported backend on the host), `vllm` (fast batched CUDA inference, `param_space: full` only), `torch` (native PyTorch generation, supports `full` and `lora`), or `mlx` (native Apple Silicon MLX generation, `param_space: full` only). |
| `batch_size` | `--es-batch-size` | `64` | Number of prompts scored per candidate at each ES step. |
| `max_new_tokens` | `--es-max-tokens` | `1024` | Maximum tokens generated per prompt rollout. |
| `temperature` | *(YAML)* | `0.0` | Rollout sampling temperature (`0.0` greedy decoding minimizes evaluation variance across candidates). |

Standard top-level recipe and CLI flags (`--model`, `--reward`, `--steps` / `budget.steps`, `--gpus`, `--engine`, `--low-memory`, `--eval`, `--export`, `--out`, `--dry-run`) work alongside `--goal es` just like every other Actuator training method.

---

## 5. Compatibility & Upfront Refusals

Actuator validates hardware, engine, quantization, and control compatibility **before downloading or loading weights**, failing loudly on invalid combinations:

- **Works cleanly with ES:**
  - Single-GPU and multi-GPU CUDA (`rollout_backend: auto`, `vllm`, or `torch`) and native Apple Silicon (`training.engine: mlx`, `rollout_backend: mlx`).
  - Full-parameter BF16/FP16 optimization (`param_space: full`) across PyTorch (`torch`/`auto`), `vllm`, and native Apple Silicon `mlx`.
  - LoRA-ES (`param_space: lora` / `--es-lora`) on the PyTorch backend (`rollout_backend: torch` or `auto` on CUDA/CPU, including 4-bit `nf4` base weights on CUDA with `--low-memory`).
  - All Actuator rewards and environments (`env:*`, `vf:*`, `harbor:`, `judge:`, `trl:*`, `FILE.py:FUNCTION`), rolling checkpoints (`actuator resume`), Stop-and-Keep (`actuator stop`, including on MLX), paired Verdict (`--eval fast`, `--eval strict`, `--eval judge:<model>`), and downstream export/compression (`actuator export --gguf`, `--vllm`, `--mlx`).
- **Refused upfront (incompatible with backpropagation-free ES):**
  - **All gradient, KL, replay, safety-anchor, curriculum, and ZClip control hooks** (`--preserve-kl`, `--adaptive-kl`, `--replay-mix`, `--preserve-safety`, `--agem`, and YAML `control.preserve`, `control.adaptive_kl`, `control.safety`, `control.curriculum`): ES computes no gradients, backward passes, or per-token KL losses, so preservation and safety-interlock control hooks do not apply.
  - **`param_space: lora` with `rollout_backend: vllm`, `rollout_backend: mlx`, or `training.engine: mlx`:** LoRA-ES uses the PyTorch backend (`rollout_backend: torch` or `auto` on CUDA/CPU), while `vllm` and `mlx` support `param_space: full`.
  - **Unsloth engine (`--engine unsloth`):** Unsloth patches autograd/backward kernels; use `--engine actuator` or `--engine trl` on CUDA/CPU, or `--engine mlx` on Apple Silicon (`param_space: full`).
  - **`param_space: full` with 4-bit quantization or LoRA flags (`--low-memory`, `--quant`, `--lora-r`, `--lora-alpha`):** Full-weight Gaussian perturbations cannot be applied directly to packed 4-bit weights or LoRA adapters. Pass `--es-lora` to run LoRA-ES on PyTorch, or omit LoRA/quantization flags for full-parameter ES.
  - **Mismatched rollout backends or GPU counts:** `rollout_backend: mlx` is refused on non-Apple-Silicon hosts; `rollout_backend: vllm` is refused when vLLM is not installed or on macOS; `transform.es.num_workers * tp_size > --gpus` is refused upfront.
  - **SFT/GRPO-only training switches:** `packing`, `padding_free`, `assistant_only_loss`, `activation_offloading`, and `training.vllm_mode` are rejected on `transform.kind: es`.

For compression and deployment after ES training, see [Modular Compression & Quantization](compress.md) and [Export, Compress, Quantize & Transform](export.md).

# Agent Harnesses: Train the Model, Improve the Harness, or Both

An **agent harness** is the runtime around a model that executes its tool loop: reading the task, calling the model, running selected tools, and iterating until done. Actuator supports four harnesses out of the box: **Pi**, **OpenCode**, **Hermes**, and **Codex**.

Improve an agent in three ways, standalone or via catalog recipes:

| Mode | What Changes | Hardware |
| --- | --- | --- |
| **Model** | A LoRA adapter trained via RL inside the harness on each task's pass/fail verifier | Linux + NVIDIA GPU + Docker 28+ |
| **Harness** | Instructions, skills, tool rules, and context-compaction settings rewritten from failures; weights stay frozen | Linux (CPU or NVIDIA) + Docker 28+ + model server |
| **Both (co-optimization)** | Alternates harness refinement and model training alongside a matched-budget weights-only arm | Linux + NVIDIA GPU(s) + Docker 28+ |

> **Linux + Docker 28+ required for container runs:** Agent-task container runs (task screening, rollouts, harness refinement, co-optimization, and harness evaluation) require **Linux with Docker Engine 28.0 or newer**, where the offline sandbox is verified. On macOS and Windows, container runs refuse cleanly before any download or compute. Regular training, non-container SFT/DPO/GRPO, and Apple Silicon MLX training are unaffected, and macOS/Windows Desktop users can target a Linux host via [Train on Another Computer](desktop.md#5-train-on-another-computer).

Every mode holds back a share of tasks from the start and scores before vs. after on those unseen tasks. When both the harness and model change, the **Verdict** breaks down each change individually and against equal-budget model training.

## 1. Prerequisites & Install

- **Linux with Docker Engine 28.0+:** Every container task runs on an isolated-gateway internal bridge network (supported since Docker 28.0), even for harness-only refinement.
- **Python 3.12+:** Required by the Harbor and OpenEnv packages.
- **Training the model:** Linux + NVIDIA GPU(s) + Docker 28+. One-card recipes target 24 GB VRAM; two-harness recipes target two cards; co-optimization targets two 24 GB cards or one 48 GB card. Actuator manages its own vLLM server.
- **Harness-only refinement:** Linux (CPU or NVIDIA) + Docker 28+ plus an accessible model server. On NVIDIA, Actuator starts vLLM itself. On CPU-only Linux, run an OpenAI-compatible server (`llama-server`, `vLLM`, or `Ollama`) serving the recipe's model on port 8000, or point to it with `ACTUATOR_LLM_URL`.
- **Reflection model (for harness refinement):** A second model that inspects failures and proposes harness edits. Supported sources:
  - Anthropic (recipes default to `claude-sonnet-5-5`) via `ANTHROPIC_API_KEY`.
  - OpenAI via `OPENAI_API_KEY`.
  - Local server (no key needed) via Ollama (`ollama/qwen3:8b`) or any OpenAI-compatible URL with `--reflection-api-base http://127.0.0.1:PORT/v1`.

```bash
# Linux + NVIDIA: training, rollouts, harness refinement, and safety guard
pip install "actuator-train[cuda,rl,harness]"

# Linux (CPU or GPU): harness refinement only
pip install "actuator-train[harness]"

# Standalone 4-dialect local capture proxy (Linux, macOS, or Windows)
pip install "actuator-train[proxy]"
```

`[harness]` bundles the task runner (`[harbor]`), tool-call safety guard (`[safeagents]`), and harness optimizers (`[optimize]`). Do not install it in the same environment as `[unsloth]`, whose pinned packages conflict with the safety guard.

## 2. Start From a Recipe

Catalog recipes under `harness/` cover Harbor container pipelines, offline trace repair, skill consolidation, native Apple Silicon MLX harness RL, trace-to-task synthesis, Company Brain splitting, and Stage-1 weight consolidation via SDFT + SKALD.

```bash
actuator recipes list --category harness
```

| Recipe | What It Does | Hardware |
| --- | --- | --- |
| `harness/harness-only-gepa` | Rewrites Pi's instructions, skills, tool rules, and compaction settings (GEPA) with frozen model weights | Linux (CPU or NVIDIA) + Docker 28+ + model server |
| `harness/harness-only-skillopt` | Writes and refines Pi's skill notes from task outcomes (SkillOpt) with frozen model weights | Linux (CPU or NVIDIA) + Docker 28+ + model server |
| `harness/harness-adapter-local-1gpu` | Trains a 4-bit adapter inside Pi on one GPU alternating serving and training | Linux + 1x 24 GB NVIDIA GPU + Docker 28+ |
| `harness/harness-adapter-multi-2gpu` | Trains separate adapters in Pi and OpenCode, then merges them into one adapter judged in both | Linux + 2x NVIDIA GPUs + Docker 28+ |
| `harness/coopt-alternating` | Alternates Pi refinement and model training for 2 rounds alongside a matched-budget weights-only arm | Linux + 2x 24 GB (or 1x 48 GB) NVIDIA GPU + Docker 28+ |
| `harness/proxy-trace-repair` | Imports captured traces, strips secrets, rewrites failing turns into `prompt`+`completion` rows (zero loss on prefix), and trains a LoRA adapter | 1x 16-24 GB CUDA GPU or Apple Silicon Mac (16 GB+) |
| `harness/sleep-skillopt-offline` | Clusters recurring failures offline and proposes skill updates of at most 1500 tokens behind leakage scans and Semantic Floor gating | Linux, macOS, or Windows (CPU or GPU, no Docker) |
| `harness/mlx-harness-adapter-mac` | Trains a 4-bit affine LoRA harness adapter on Apple Silicon unified memory via MLX clipped GRPO, zero-copy base KL, and chunked LM-head logprobs | Apple Silicon Mac (16 GB+ unified memory, no Docker) |
| `harness/trace-to-tasks-synth` | Converts Claude Code, Codex, Pi, OpenCode, or ATIF traces into verified Harbor task bundles (`repair`, `build`, `extend`) | Any CPU (Docker 28+ optional for container checks) |
| `harness/company-brain-safe-split` | Ingests mixed-ACL docs into SQLite retrieval and exports only cleared `weight_eligible` org-wide procedures to skill cards and training rows | Any CPU (no GPU, no Docker) |
| `harness/company-brain-sdft-skald` | Chains Stage-0 `company_brain` (`brightendata`) rows (`$company_brain`) and skill cards (`$company_brain_skills`) into Stage-1 `sdft` (`teacher_model_kind: base`) with SKALD teacher views | Linux + 1x 24 GB NVIDIA GPU (no Docker) |

Preview, customize, and run any recipe:

```bash
actuator run harness/harness-only-gepa --dry-run
actuator run harness/harness-only-gepa

actuator recipes fetch harness/harness-only-gepa --out my-agent.yaml
actuator run my-agent.yaml --reflection-model ollama/qwen3:8b
```

`--reflection-model` and `--reflection-api-base` override the recipe's reflection model for that run.

Container recipes execute an ordered list of steps:

1. **`verifier_hygiene`:** Screens each task's verifier (section 4).
2. **`qualify`:** Splits tasks into training, tuning, and held-back sets (section 4).
3. **`harness_adapter`**, **`harness_refine`**, or **`coopt`:** Trains the model, refines the harness, or alternates both.
4. **`super_adapter`** or **`lora_soup`** *(optional)*: Joins multiple adapters into one (section 7).
5. **`eval_harness`:** Scores before vs. after on held-back tasks (section 5).
6. **`bundle`:** Packages outputs and the Verdict (section 8).

Incompatible or misordered steps are refused before downloading weights, with the reason and fix.

## 3. Start From One Command

`actuator train` builds the same step pipeline directly from a task set:

```bash
# Train an adapter inside Pi, judged on held-back tasks
actuator train harbor:harness-hub/termgrade-train-harbor --model Qwen/Qwen3-4B --harness pi

# Improve Pi's instructions with frozen weights
actuator train harbor:harness-hub/termgrade-train-harbor --model Qwen/Qwen3-4B \
  --harness pi --harness-opt gepa --reflection-model claude-sonnet-5-5

# Co-optimize both in turns
actuator train harbor:harness-hub/termgrade-train-harbor --model Qwen/Qwen3-4B \
  --harness pi --coopt alternating --harness-opt gepa --reflection-model claude-sonnet-5-5
```

| Flag | Purpose |
| --- | --- |
| `--harness NAME` | Tool-loop harness: `pi`, `opencode`, `hermes`, or `codex` |
| `--harness-opt gepa` / `skillopt` | Rewrite harness instructions (`gepa`) or write skill notes (`skillopt`) |
| `--coopt alternating` | Alternate harness refinement and model training, plus a matched-budget weights-only arm for synergy comparison |
| `--reflection-model MODEL` | Reflection model (required on CLI when refining a harness, or via `ACTUATOR_REFLECTION_MODEL`; best from another model family) |
| `--reflection-api-base URL` | Custom OpenAI-compatible URL for the reflection model |
| `--guard` | Inspect every agent command locally and block unsafe calls |
| `--efficiency-shaping` | Reward passing attempts that solve tasks in fewer tool calls |
| `--no-eval` | With `--harness` alone: train on all tasks with no held-back Verdict |

Pass `harbor:<owner/name>` (optionally pinned with `@<commit>`) or a local directory of task folders (each containing `task.toml`). Use `--dry-run` to inspect or save the generated pipeline without running it.

`harbor:<owner/name>` without `--harness` trains the model as its own shell agent with no external harness (see [Reinforcement Learning](rl.md#harbor-docker-container-sandboxes-harbor)).

### Default Task Set

The Harbor catalog recipes use `harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa` (Apache-2.0): 904 offline terminal tasks on one public image with reference solutions. If that upstream repo becomes unavailable, point `dataset:` at any other offline Harbor task set.

`actuator-train` ships a pre-screened verifier hygiene seed pack for this pinned commit (`actuator/harness/hygiene_seeds/termgrade-151205e3-harbor-0.25.0.json.gz`: 2,707 cached checks covering all 904 tasks, with 682 passed, 222 quarantined, and 0 unchecked). First runs reuse these checks automatically instead of re-screening for hours.

Hub task sets cache locally under `~/.cache/actuator/task-sets/` with a completeness marker for offline reuse; partial snapshots are refused. Tasks declaring internet access are excluded with a count, and sets with zero offline tasks are refused before start.

## 4. Task Screening, Splitting & Sandbox Isolation

**Verifier hygiene.** Before training or tuning, Actuator runs three control checks on each task: the reference solution must pass, a no-op must fail, and a known wrong answer must fail. Tasks without a reference run the two failure checks. Failing tasks are quarantined with verifier logs. Infrastructure failures (Docker, networking, image pull, container startup) leave a task *unchecked* rather than quarantined so it retries next run. Too few passed tasks aborts before training. Results cache by content hash in `~/.cache/actuator/hygiene` (with shipped seed packs consulted after local cache). Set `cache: false` to force fresh checks.

**Task splitting.** Passed tasks are grouped by family (declared category or shared folder prefix) and split into **training** (model updates and reflection reads), **tuning** (gates harness edits), and **held-back** (scored once at the Verdict). The step also reports the minimum detectable gain for the held-back set size.

**Offline sandbox (Linux + Docker 28+).** Every rollout batch shares an isolated Docker bridge network created with `--internal --ipv6=false --opt com.docker.network.bridge.gateway_mode_ipv4=isolated` (verified via `docker network inspect`). Task containers have no internet route, no IPv6, and no host gateway access.

- **Single model relay:** The only egress goes to Actuator's confined relay container (`http://actuator-relay:8080`, read-only root, all capabilities dropped), which forwards to the host capture proxy's `0600` Unix socket.
- **Proxy enforcement:** The capture proxy checks per-trajectory HMAC-SHA256 bearer tokens in constant time, allowlists only `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, and `/v1/models` (blocking all vLLM control/dev endpoints), and optionally routes through `atif-scan` (`--guard`).
- **Phase egress and container hardening:** Harbor enforces `no-network` during container start, setup, and verifier phases (restricting egress to `actuator-relay` only during the agent phase). Task containers drop `MKNOD`, `NET_RAW`, `SETPCAP`, and `SYS_CHROOT`, enable `no-new-privileges:true`, enforce pids/memory limits, strip host environment variables to a minimal allowlist, and reject Compose files that add services, networks, ports, host mounts, privilege escalation, or `environment/` symlinks.
- **Documented boundaries:**
  - *One-time harness pre-baking:* Installing a pinned harness into a task image runs once under Harbor's hostname allowlist (distro mirrors, GitHub, npm/PyPI) with the same container hardening, then verifies under `--network none`.
  - *Same-batch trials:* Concurrent attempts in one batch share that batch's isolated bridge network (containers drop `NET_RAW` and Harbor restricts egress to `actuator-relay`).

**Pinned harness versions.** Rollout containers have no internet, so each harness is pre-baked once per task image into a content-addressed Docker image (`actuator-harness/<name>:<key>`). Default pins: **Pi** `0.85.1`, **OpenCode** `1.18.30`, **Hermes** `0.22.6`, **Codex** `0.174.0`. Override pins at the top of a recipe:

```yaml
harness_versions:
  pi: "0.85.1"
```

Unpinned harnesses are refused before start.

## 5. Reading the Verdict

Evaluation runs the baseline and candidate agents on every held-back task multiple times (`3` by default) and compares results task by task:

- **Success rate:** Mean per-task pass rate. The Verdict calls *better* or *worse* only when backed by a paired Wilcoxon signed-rank test and 95% bootstrap confidence interval; otherwise it reports indeterminate.
- **Timeouts vs. infrastructure failures:** Timeouts count as task outcomes, never dropped. On `AgentTimeoutError`, the verifier grades whatever the agent produced; on `VerifierTimeoutError`, the attempt scores `0.0`. Both set `ok=False` so training skips them. Infrastructure failures (Docker, container, model server, or proxy crashes) are excluded from scores (never counted as `0.0`), keep the Verdict indeterminate, and report exact counts.
- **Cost per task:** Output tokens, tool calls, and wall time are compared only on tasks solved on every attempt both before and after (minimum 10 tasks), avoiding bias from newly solved harder tasks.
- **Behavior checks:** Flags tool-call loops, compaction loops, and malformed tool calls.

Run `actuator explain RUN` (`--plain` or `--json`). The Verdict is advisory by default; `--strict-gate` blocks export and exits with code `2` on regressions, behavior failures, or infrastructure errors.

### Co-Optimization Grid

When both the harness and model change, the Verdict scores all four combinations on the held-back set:

| | Original Model | Trained Model |
| --- | --- | --- |
| **Original Harness** | Baseline | Trained model alone |
| **Improved Harness** | Harness change alone | Combined result |

`recipes/catalog/harness/coopt-alternating.yaml`, `actuator train --coopt alternating`, and Studio **Setup -> Agent Tasks -> Both** run a matched-budget weights-only arm (`run_matched_budget_arm: true`) so `synergy_over_best_single_lever` compares equal rollout budgets. Setting `run_matched_budget_arm: false` in a custom recipe skips that arm and omits synergy. If no harness edit clears the tuning split, the Verdict notes that only the model changed.

### Reasoning Setting

Adapters learn at the reasoning setting active during training (`training.enable_thinking`; catalog recipes default to off) and can regress if evaluated at a lower setting. Actuator records `trained_reasoning` and `evaluated_reasoning` in receipts, bundles, and Hub model cards, evaluates at the trained setting by default, and warns on mismatch in the Verdict, `actuator explain`, and Studio Export.

### Re-Evaluating on Other Tasks

```bash
actuator eval runs/harness-adapter-local-1gpu --harness pi \
  --eval harbor:harness-hub/termgrade-train-harbor \
  --against Qwen/Qwen3-4B --out runs/judged-again
```

Requires Linux with Docker 28+. Accepts a run folder, exported bundle, adapter, or harness patch folder. Flags include `--k-attempts N` (default `3`), `--reasoning-effort off|on|low|medium|high|xhigh`, `--effort-frontier full` (adds low and high effort arms), `--llm-url`, and `--strict-gate` (exit `2` on failure). On NVIDIA GPUs, Actuator manages vLLM and loads adapters automatically. On CPU-only Linux, `--llm-url` must serve the `--against` base model (and support LoRA loading when judging an adapter). Writes `harness_verdict.json` to `--out` and cleans up containers, networks, and vLLM on `SIGTERM` or Cancel.

## 6. Using Actuator Studio

In the desktop app or `actuator ui`, open **New Training Run -> Agent Tasks**.

- **Platform gate:** On macOS and Windows, **Agent Tasks** and **Judge on Another Test** (with a harness) show a Linux + Docker 28+ notice and disable **Start**. Connect to a Linux host via **Library -> This Computer -> Train on Another Computer**.
- **Recipe picker:** Lists harness recipes with local compatibility status. **Use** fills the form; **Customize blocks ->** sends the synthesized pipeline to **Build a Pipeline**.
- **Configuration:** Pick a Harbor task set or local folder, harness (`Pi`, `OpenCode`, `Hermes`, `Codex`), target (**The Model**, **The Harness**, or **Both**), harness optimizer (**Rewrite Instructions** / GEPA or **Teach Skills** / SkillOpt), reflection model, and **Safety guard**. Held-back Verdict evaluation is always enabled.
- **Preflight checklist:** **Before This Can Run Here** lists missing add-ons (**Install All Agent Add-ons...**), Docker state, reflection credentials, model server status, or unpinned harnesses. **Start Training** unlocks once clear.
- **Monitoring and export:** **Training** shows per-step progress, quarantined/unchecked counts, and kept harness edits. **Verdict** renders pass rates, task tallies, cost metrics, behavior checks, the co-optimization grid, reasoning settings, and SVG charts (**Arm Progression**, **Solve Rate by Output Token Budget**, **Effort Frontier**). **Export** shows the harness diff (**Copy Changes**), trained adapter, **Bundle Contents** SHA-256 table, and **Download Bundle (.zip)** (refused if any sealed file changed).

### Build a Pipeline (Visual Block Canvas)

Open **Build a Pipeline** in the sidebar to assemble `steps:` pipelines visually or edit raw YAML:

- **Visual Blocks | YAML:** Loads `steps:` recipes into stage-grouped cards (`0 Prep & Data`, `1 Train & Refine`, `2 Behavioral Surgery`, `3 Compose`, `7 Verify & Deliver`), or opens `stages:` and single-stage recipes in YAML mode.
- **Live validation:** Checks compatibility, ordering, and readiness without loading weights, showing **Ready**, **Order**, **Note**, or **Blocked** badges and a one-click **Fix Order Automatically** action. Refusal removal (`abliterate`) stays locked unless enabled in **Settings -> For Experts**.
- **Train Again:** Reruns preserve recipe blocks, comments, and reflection-model overrides.

## 7. Combine Adapters

Join adapters trained for different harnesses or tasks without loading the base model (requires PyTorch via `[cuda]`, `[mlx]`, or `[trl]`):

```bash
# Stack ranks side by side for multi-harness use (each scaled by --weight, default 0.5)
actuator merge --super-adapter runs/pi/export-adapter runs/opencode/export-adapter --out runs/both

# Weighted blend: exact (cat, default) or rank-compressed (svd)
actuator merge --lora-soup runs/a/export-adapter runs/b/export-adapter \
  --weights 0.7 0.3 --method svd --svd-rank 32 --out runs/blend
```

Writes the merged adapter and `adapter_composition.json` (`--json` prints the summary). `--super-adapter` reports adapter overlap warnings. Plain matrix averaging (PEFT `linear`) is refused because it introduces unlearned cross-terms. Mismatched base models, DoRA, rsLoRA, mixed 4-bit/16-bit adapters, differing `--acl-scope` tags, or total rank above `--max-lora-rank` are refused before write. Inside a recipe, `super_adapter` or `lora_soup` can tune weights on the tuning split (`tune_weights_on_dev: true`).

## 8. Export the Bundle

Harness runs package outputs into `RUN/bundle/`:

- `adapter/`: Trained adapter with a model card tagged `harness-adapter` and `trained_reasoning`.
- `harness_patch/`: Updated harness files (`system_prompt.md`, `skills/`, `tool_rules.yaml`, `compaction_config.json`) plus `patch.diff`.
- `verifiers/manifest.json`: Checked, quarantined, and held-back task lists.
- `verdict.json` and `receipt.json`: Verdict metrics and run provenance.
- `bundle_manifest.json`: Per-file SHA-256 digests, `bundle_sha256`, access tag, and Verdict summary.

Export with an audience tag (`public`, `org`, `tenant:<id>`, or `group:<id>`) and verify digests:

```bash
actuator export runs/coopt-alternating --bundle --acl-scope org --out shipped
actuator export runs/harness-only-gepa --harness-patch --out shipped-harness
actuator explain shipped/bundle
```

`actuator explain` verifies every file's SHA-256 digest and `bundle_sha256` before rendering `--plain`, `--md`, or `--json`. To apply a harness patch, copy the files from `harness_patch/` into your agent configuration. Load `adapter/` beside its base model at `trained_reasoning`.

## 9. Python SDK

```python
import actuator

# Run the same pipeline as the CLI (Linux + Docker 28+)
run = actuator.train(
    data="harbor:harness-hub/termgrade-train-harbor",
    model="Qwen/Qwen3-4B",
    harness="pi",                          # "pi" | "opencode" | "hermes" | "codex"
    harness_opt="gepa",                    # "gepa" | "skillopt"
    reflection_model="claude-sonnet-5-5",
    # coopt="alternating",                 # co-optimize both with matched-budget arm
    out="runs/pi-harness",
)
print(run.verdict.summary)

# Run a catalog recipe
run = actuator.run("harness/harness-only-skillopt")

# Export delivery bundle
run.export(bundle=True, out="shipped")

# Evaluate a run folder, bundle, adapter, or harness patch
verdict = actuator.evaluate(
    "runs/pi-harness",
    data="harbor:harness-hub/termgrade-train-harbor",
    harness="pi",
    against="Qwen/Qwen3-4B",
    out="runs/judged",
    # reasoning_effort="off",
    # effort_frontier="full",
)
print(verdict.status, verdict.summary)

# Merge adapters
actuator.merge(
    mode="super_adapter",
    adapters=["runs/pi/export-adapter", "runs/opencode/export-adapter"],
    out="runs/both",
)

# Load traces, run single-turn repair, or run offline SkillOpt-Sleep
from actuator.harness.skillopt_sleep import SkillOptSleepConfig
from actuator.harness.trace_repair import TraceRepairConfig

traces = actuator.load_traces("runs/proxy/traces.sqlite")
repair = actuator.repair_traces(
    traces,
    "runs/repaired.jsonl",
    config=TraceRepairConfig(require_weight_eligible=True),
)
sleep_out = actuator.run_skillopt_sleep(
    traces=traces,
    surface=surface,
    split=split,
    out_dir="runs/sleep",
    config=SkillOptSleepConfig(proposal_only=True),
)
```

`actuator.evaluate(..., harness=NAME)` runs the same `judge_in_harness` path as `actuator eval --harness`, including pre-spend platform, pin, and endpoint checks, managed vLLM on NVIDIA (or `llm_url`), `SIGTERM` cleanup, `k_attempts`, `reasoning_effort`, `effort_frontier="full"`, `harness_patch`, and `strict_gate=True`. Pass `base_rollouts` and `candidate_rollouts` (plus optional `effort_frontier_arms`) to score existing rollouts without starting containers.

## 10. Capture Proxy, Offline Trace Repair, MLX Harness RL & Co-Opt Blocks

### 4-Dialect Capture Proxy (`actuator proxy`)

Record agent sessions across **OpenAI Chat Completions**, **OpenAI Responses**, **Anthropic Messages**, and **Google Gemini** (`alt=sse` and JSON) into a `0600` SQLite WAL store. Includes unconditional pre-write secret redaction, DNS-pinned SSRF protection, a default-deny route allowlist, and optional `--guard` (`atif-scan`):

```bash
pip install "actuator-train[proxy]"
actuator proxy start --upstream http://127.0.0.1:8000 --db runs/proxy/traces.sqlite --acl-scope org
actuator proxy status --db runs/proxy/traces.sqlite
actuator proxy export --db runs/proxy/traces.sqlite --format jsonl --out runs/proxy/traces.jsonl
actuator proxy inspect --db runs/proxy/traces.sqlite --limit 10
```

Whenever any body, URL, or header requires secret redaction or exceeds the body cap, captured `prompt_token_ids`, `completion_token_ids`, and `logprobs` are dropped so redacted secrets cannot persist as token IDs.

### Single-Turn Trace Repair & Offline SkillOpt-Sleep

`actuator.load_traces()` auto-detects eight formats (`proxy_sqlite`, `proxy_jsonl`, `atif`, `sitrep`, `claude_code`, `codex`, `opencode`, `pi_hermes`), intersecting session ACL scopes and fail-closed `weight_eligible` flags:

- **`trace_repair` -> `trace_sft` (`recipes/catalog/harness/proxy-trace-repair.yaml`):** Backtracks from tool errors to the preceding assistant turn, rewrites that single turn with a reflection model, verifies the continuation (`verification_mode: verified` by default), and writes `prompt`+`completion` JSONL. SFT applies zero loss to the prefix and trains only on the rewritten turn (capped at `<=400` repaired and `<=50` passing rows).
- **`skillopt_sleep` (`recipes/catalog/harness/sleep-skillopt-offline.yaml`):** Clusters recurring failure signatures across offline traces with `train`/`dev`/`test` isolation and leakage scanning. Proposes `skills/` edits that keep the skill at or below 1500 tokens and never cut one down below 300 (a shorter skill may grow in steps), behind the Semantic Floor and dev promotion gate. Runs on Linux, macOS, or Windows without Docker.

### Apple Silicon MLX Harness RL & Relative Group Judge

- **Apple Silicon MLX (`recipes/catalog/harness/mlx-harness-adapter-mac.yaml`):** Runs clipped GRPO on 4-bit affine LoRA adapters (`quantization: affine4|affine8`) on unified memory with chunked LM-head logprobs (`mx.checkpoint`), zero-copy base-reference KL via adapter toggling (refusing DoRA), and local `env:*` rollouts (no Docker).
- **Relative group judge (`judge:group:<model>`):** Scores groups of completions across circular permutations to cancel position bias. Pre-spend checks refuse same-family Policy/Verdict judging and block combining `judge:group:` with efficiency shaping without a deterministic verifier.

### Opt-In Co-Optimization Blocks (`actuator/harness/blocks/`)

Independent stdlib-only co-optimization modules (`enabled=False` by default, zero overhead when omitted):

- **`GUARD`:** Directional regret, soft-HURT guardrail, and rejection ledger.
- **`RRSI`:** Annealed exploration budget, stall redirect, overfit critic, and harness pruner.
- **`Brightendata`:** 4-stage static -> counterexample -> paired-verify -> noise-calibrated dev rule gate.
- **`CoEvo-RSI`:** Training-only failure attribution isolated from grader verdicts.
- **`EDG`:** Minimal-harness ablation adapter.

## 11. Stage-1 On-Policy Distillation and Weight-Memory Consolidation

Actuator provides four Stage-1 on-policy distillation blocks (`sdft`, `sdpo`, on-policy `distill`, and `mopd`) backed by TRL `>=1.19,<1.20`. Run them standalone (`actuator train` or single-stage YAML) or inside `steps:` pipelines alongside `company_brain` and `eval_heldout`:

| Block / Goal | Trainer & Teacher | Hardware | Starter Recipe |
| --- | --- | --- | --- |
| **`sdft`** (`--goal self-distill`, `sdft`) | TRL `SDFTTrainer` with `teacher_model_kind: ema\|base\|live` + optional `SKALD` skill-card teacher views (`$company_brain_skills`) | 1x 24 GB NVIDIA CUDA GPU (no Docker) | `harness/company-brain-sdft-skald`, `distill/self-distill-1gpu` |
| **`sdpo`** (`--goal sdpo`) | TRL `SDPOTrainer` on verifiable rewards, built-in environments, or environment feedback with `teacher_model_kind: ema\|base\|live` + optional `SKALD` | 1x 24 GB NVIDIA CUDA GPU (no Docker) | `distill/sdpo-verifiable-math-1gpu` |
| **On-policy `distill`** (`training.distill_on_policy: true`) | TRL `DistillationTrainer` (chunked divergence loss) with single `teacher_model` or named `teacher_models` (`teacher_id` routing) + optional `Uni-MOPD` merge init | 1x 24 GB+ NVIDIA CUDA GPU | `distill/uni-mopd-local-1gpu` |
| **`mopd`** (`--goal mopd`) | TRL `AsyncDistillationTrainer` with loopback student + teacher vLLM servers (or external `teacher_server_urls`) and runtime LoRA hot-reload | 2+ NVIDIA CUDA GPUs (16-bit weights, `actuator-train[cuda,rl]`) | `distill/mopd-async-2gpu` |

### Weight-Memory Consolidation (`sdft` + `SKALD`)

Chain Stage-0 `company_brain` (`mode: brightendata`) into Stage-1 `sdft` via `dataset: "$company_brain"` and `skald_skill_cards_dir: "$company_brain_skills"` (`recipes/catalog/harness/company-brain-sdft-skald.yaml`). Setting `teacher_model_kind: base` toggles off the LoRA adapter to score with the frozen base model at zero extra teacher VRAM. `SKALD` validates every Markdown skill card fail-closed against symlink escapes, ACL widening, `weight_eligible: false`, secrets, revoked documents, and verifier hint leakage. It strips explicit answers and injects the procedural card into the teacher's `privileged_context` while the student trains from the prompt alone. See [Two-Layer Company Brain](company-brain.md) for details.

### Verifiable-Reward Self-Distillation (`sdpo`)

`sdpo` runs single-turn on-policy self-distillation from deterministic verifiers (`environment: env:math-verify`, `reward: ...`), environment feedback (`include_environment_feedback: true`), or `SKALD` skill cards (`skald_enabled: true`, optional `skald_advantage_gate: true`). Under default `teacher_model_kind: ema`, the moving-average LoRA teacher stays excluded from exports and saves to `teacher_ema.safetensors` inside checkpoints for resume. Because `SDPOTrainer` is single-turn, pairing `sdpo` with multi-turn `--harness` runs is refused pre-load; use `grpo` or `harness_adapter` instead.

### Multi-Teacher `distill`, `Uni-MOPD` Warm-Start & Async `mopd`

- **Multi-teacher routing (`teacher_models`):** On-policy `distill` and `mopd` accept a named map (`teacher_models: {general: ..., reasoning: ...}`) routed per row by a `teacher_id` column (validated across all splits pre-train).
- **Training-free `Uni-MOPD` warm-start (`uni_mopd_init_adapters`):** Pass two or more compatible specialist LoRA directories before on-policy `distill` or `mopd`. Actuator checks base model, revision, and ACL scope from metadata first, then merges them on CPU via exact task-vector `svd` (default, projecting to `uni_mopd_target_rank` or `lora.r`) or `cat` (`linear` is refused).
- **Multi-server async `mopd` (`>=2` NVIDIA CUDA GPUs):** Requires 16-bit weights (no `quantization`), `training.use_vllm: true`, `training.vllm_mode: async`, and `engine: actuator|trl` (refused on `<2` GPUs, CPU, macOS/MLX, `use_liger_kernel: true`, or `unsloth`). On 2 GPUs, GPU 0 trains while GPU 1 hosts student and teacher vLLM servers with split memory; on 3+ GPUs, servers get dedicated GPUs. For existing teacher servers, pass `transform.teacher_server_urls`: Actuator probes `/health` and `/v1/models` pre-spend to verify `max_model_len` exceeds student context while refusing redirects and link-local/metadata hosts. Set `training.beta: 0.0` (forward KL) to consume all `trainer_args.teacher_top_k` teacher logprobs (`beta: 1.0` uses only the sampled token).
- Optional `transform.skald_tilt_init > 0.0` applies annealed exponential tilting to teacher logits under `full_logits` or `topk_logits` (refused under `sampled_token`).

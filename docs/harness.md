# Agent Harnesses: Train the Model, Improve the Harness, or Both

An **agent harness** is the program around a model that runs its tool loop: it reads the task, asks the model what to do, runs the commands and tools the model picks, and keeps going until the task is done. Actuator works with four of them out of the box: **Pi**, **OpenCode**, **Hermes** and **Codex**.

Actuator can improve an agent in three ways, each one a block you can run alone or from a ready-made recipe:

| Way | What changes | Where it runs |
| --- | --- | --- |
| **The model** | A small LoRA adapter, trained by letting the model work through tasks inside the harness (reinforcement learning on each task's own pass/fail check) | Linux with an NVIDIA graphics card and Docker 28 or newer |
| **The harness** | The harness's instructions, skills, tool rules and context-compaction settings, rewritten from what went wrong; the model stays as it is | Linux (CPU or NVIDIA) with Docker 28 or newer and a model server |
| **Both, in turns** | The harness is improved, then the model is trained in it, then again (co-optimization), alongside a matched-budget weights-only arm | Linux with NVIDIA graphics cards and Docker 28 or newer |

> **Linux + Docker 28+ only for agent-task containers in this release:** Agent-task container runs (task screening, rollouts, harness refinement, co-optimization, and harness evaluation) require **Linux with Docker Engine 28.0 or newer**, where the isolated offline task sandbox has been verified. On macOS and Windows, agent-task container runs are cleanly refused before any download or compute with a plain message; regular training, non-container SFT/DPO/GRPO, and Apple Silicon MLX training are unchanged, and you can connect the Desktop App on macOS or Windows to a Linux host via [Train on Another Computer](desktop.md#5-train-on-another-computer).

Every way ends the same: a share of the tasks is held back from the start, never used to train or tune anything, and the agent is scored on those tasks before and after. You get a paired **Verdict** on whether the agent got better, and, when both the harness and the model changed, a grid of what each change did on its own and against equal-budget model training.

---

## 1. What You Need

- **Linux with Docker Engine 28.0 or newer**, running. Every task runs in its own container on an isolated-gateway internal bridge network (supported from Docker 28.0), also when only the harness is improved. On macOS and Windows, agent-task container runs are cleanly refused in this release.
- **Python 3.12** or newer for the agent-task packages (Harbor and OpenEnv require it).
- **To train the model:** Linux with NVIDIA graphics cards and Docker 28+. The one-card recipe targets a 24 GB card; the two-harness recipe two cards; the co-optimization recipe two 24 GB cards or one 48 GB card. Actuator starts and manages its own vLLM model server.
- **To improve the harness only:** Linux (CPU or NVIDIA) with Docker 28+, and the model served somewhere Actuator can reach. On an NVIDIA card Actuator starts vLLM itself. On a CPU-only Linux host, start an OpenAI-compatible server (llama-server, vLLM, or Ollama) that serves the recipe's model under that name on port 8000, or point Actuator at it with `ACTUATOR_LLM_URL`.
- **A reflection model**, to improve the harness: a second model that reads what went wrong and proposes changes. Any of:
  - a Claude model (the recipes use `claude-sonnet-5-5`), with `ANTHROPIC_API_KEY` set where Actuator starts;
  - an OpenAI model, with `OPENAI_API_KEY` set;
  - a model on your own computer, which needs no key: through Ollama (`ollama/qwen3:8b`), or any OpenAI-compatible server named with `--reflection-api-base http://127.0.0.1:PORT/v1`.

Install:

```bash
# Linux with NVIDIA: everything (training, rollouts, harness improvement, safety guard)
pip install "actuator-train[cuda,rl,harness]"

# Linux (CPU or GPU), improving the harness only
pip install "actuator-train[harness]"

# Standalone 4-dialect local BYO-agent capture proxy (Linux, macOS, or Windows)
pip install "actuator-train[proxy]"
```

`[harness]` holds the agent-task runner (`[harbor]`), the tool-call safety guard (`[safeagents]`) and the harness optimizers (`[optimize]`). It cannot be installed in the same environment as the Unsloth engine (`[unsloth]`), whose pinned libraries conflict with the safety guard's.

---

## 2. Start From a Recipe

Eleven ready-made recipes under `harness/` cover container-based Harbor pipelines, offline trace repair and skill consolidation, native Apple Silicon MLX harness-adapter RL, local trace-to-task synthesis, the two-layer Company Brain split, and Stage-1 Company Brain weight consolidation via SDFT + SKALD.

```bash
actuator recipes list --category harness
```

| Recipe | What it does | Hardware |
| --- | --- | --- |
| `harness/harness-only-gepa` | Rewrites Pi's instructions, skills, tool rules and context-compaction settings (GEPA) with the model unchanged | Linux (CPU or NVIDIA) + Docker 28+ + a model server |
| `harness/harness-only-skillopt` | Writes and refines Pi's skill notes from what happens on each task (SkillOpt) with the model unchanged | Linux (CPU or NVIDIA) + Docker 28+ + a model server |
| `harness/harness-adapter-local-1gpu` | Trains a 4-bit adapter inside Pi; one card takes turns serving the model and training it | Linux + one 24 GB NVIDIA card + Docker 28+ |
| `harness/harness-adapter-multi-2gpu` | Trains one adapter inside Pi and one inside OpenCode, then joins them into one adapter judged in both | Linux + two NVIDIA cards + Docker 28+ |
| `harness/coopt-alternating` | Improves Pi and trains the model in turns for 2 rounds, and also trains the model alone on the same rollout budget so the Verdict can say whether doing both beat doing either | Linux + two 24 GB NVIDIA cards (or one 48 GB) + Docker 28+ |
| `harness/proxy-trace-repair` | Imports captured agent traces, strips secrets, rewrites failing assistant turns into `prompt`+`completion` rows (zero loss on prefix turns), and fine-tunes a LoRA adapter | 1× 16–24 GB CUDA GPU or Apple Silicon Mac (16 GB+ unified memory) |
| `harness/sleep-skillopt-offline` | Clusters recurring failure signatures across captured traces offline and proposes bounded 300–1500 token skill updates behind leakage scans and optional Semantic Floor gating | Linux, macOS, or Windows (CPU or GPU, no Docker) |
| `harness/mlx-harness-adapter-mac` | Trains a 4-bit affine LoRA harness adapter natively on Apple Silicon unified memory using MLX clipped GRPO, zero-copy base-reference KL, and chunked LM-head logprobs | Apple Silicon Mac (Apple M1 / Apple M2 / Apple M3 / Apple M4, 16 GB+ unified memory, no Docker) |
| `harness/trace-to-tasks-synth` | Converts Claude Code, Codex, Pi, OpenCode, or ATIF traces into 4-control verified Harbor task bundles (`repair`, `build`, `extend`) | Any CPU (Docker 28+ optional for container verification) |
| `harness/company-brain-safe-split` | Ingests mixed-ACL docs into SQLite retrieval and consolidates only cleared `weight_eligible` org-wide workflows/procedures into skill cards and training rows | Any CPU (zero GPU, zero Docker) |
| `harness/company-brain-sdft-skald` | Chains Stage-0 `company_brain` (`brightendata`) rows (`$company_brain`) and skill cards (`$company_brain_skills`) into Stage-1 `sdft` (`teacher_model_kind: base`) with SKALD abstract skill-card teacher views and built-in held-out/canary checks | Linux + one 24 GB NVIDIA card (no Docker) |

Check one, then run it:

```bash
actuator run harness/harness-only-gepa --dry-run    # read-only: the steps, the checks, what is missing
actuator run harness/harness-only-gepa
```

To change anything (the model, the harness, the task set, the number of tries, the reflection model), copy the recipe and edit it:

```bash
actuator recipes fetch harness/harness-only-gepa --out my-agent.yaml
actuator run my-agent.yaml --reflection-model ollama/qwen3:8b
```

`--reflection-model` and `--reflection-api-base` on `actuator run` replace the recipe's reflection model for this run.

Every recipe is a list of steps, run in order, each one feeding the next:

1. **`verifier_hygiene`**: checks that each task's own pass/fail check can be trusted (section 4).
2. **`qualify`**: splits the tasks into training, tuning and held-back sets (section 4).
3. **`harness_adapter`**, **`harness_refine`** or **`coopt`**: trains the model, improves the harness, or both in turns.
4. **`super_adapter`** or **`lora_soup`** (optional): joins several adapters into one (section 7).
5. **`eval_harness`**: scores the agent before and after on the held-back tasks (section 5).
6. **`bundle`**: packages what changed with its Verdict (section 8).

Steps that do not fit together, or are in the wrong order, are refused before anything is downloaded, with the reason and the fix.

---

## 3. Or Start From One Command

`actuator train` builds the same steps for you from a task set:

```bash
# The model: train an adapter inside Pi, judged on held-back tasks
actuator train harbor:harness-hub/termgrade-train-harbor --model Qwen/Qwen3-4B --harness pi

# The harness: improve Pi's instructions with the model unchanged
actuator train harbor:harness-hub/termgrade-train-harbor --model Qwen/Qwen3-4B \
  --harness pi --harness-opt gepa --reflection-model claude-sonnet-5-5

# Both, in turns
actuator train harbor:harness-hub/termgrade-train-harbor --model Qwen/Qwen3-4B \
  --harness pi --coopt alternating --harness-opt gepa --reflection-model claude-sonnet-5-5
```

| Flag | What it does |
| --- | --- |
| `--harness NAME` | The harness that runs the tool loop: `pi`, `opencode`, `hermes` or `codex` |
| `--harness-opt gepa` / `skillopt` | Improve the harness: rewrite its instructions (GEPA), or write skill notes (SkillOpt) |
| `--coopt alternating` | Improve the harness and train the model in turns; also trains the model alone on the same rollout budget (one extra training run) so the Verdict can report whether doing both beat either alone |
| `--reflection-model MODEL` | The reflection model; improving the harness from the command line has no default, so name one here or in `ACTUATOR_REFLECTION_MODEL` (best from another family than the model being improved) |
| `--reflection-api-base URL` | Its OpenAI-compatible server, when it is not the provider's usual address |
| `--guard` | Check every command the agent is about to run, on this computer, and block unsafe ones |
| `--efficiency-shaping` | While training the model, reward solving a task in fewer tool calls (only on attempts that pass) |
| `--no-eval` | With `--harness` alone: train on every task and hold none back (no Verdict) |

The task set is `harbor:<owner/name>` (optionally `@<commit>` to pin it) or a folder on your computer with one folder per task, each holding a `task.toml`. Add `--dry-run` to see the steps it wrote without running anything; save that output as a recipe to edit and rerun.

`harbor:<owner/name>` **without** `--harness` is a different route: it trains the model as its own command-line agent, with no outside harness (see [Reinforcement Learning](rl.md#5-harbor-docker-container-sandboxes-harbor-experimental)).

### The default task set

All five catalog harness recipes use `harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa` (Apache-2.0): 904 terminal tasks on one public image, all with reference solutions and each declaring no internet access. Its dataset card asks that the repository be kept private, so it may become unavailable; if it does, point the recipe's `dataset:` lines at another Harbor task set that runs offline.

`actuator-train` ships a pre-screened verifier hygiene seed pack for this pinned task set (`actuator/harness/hygiene_seeds/termgrade-151205e3-harbor-0.25.0.json.gz`: 2,707 cached control checks across the 904 tasks — 682 passed, 222 quarantined, 0 unchecked), so first-time preset runs skip hours of redundant hygiene checks and start straight from the 682 clean tasks.

Any Harbor task set works: on Hugging Face by its owner and name, or a folder of your own tasks. Hub task sets are cached locally as real files (`~/.cache/actuator/task-sets/`) with a completeness marker so offline reruns work once downloaded and partial snapshots are refused loudly. Tasks that declare they need the internet are left out with a count (agent tasks run with no network, section 4); a set where none would be left is refused before anything runs.

---

## 4. How Tasks Are Checked and Run

**Checking each task before any model runs.** A task is only useful if its own pass/fail check is right. Before anything is trained or tuned, Actuator runs three checks on every task: its reference solution must pass, doing nothing must fail, and a known wrong answer must fail. A task that fails any of them is set aside, with the tail of its checker's output so you can see why. A task that ships no reference solution gets the two checks that must fail. When a check could not run because of this computer (Docker, its networks, an image download, a container that would not start), the task is neither passed nor set aside: it is listed as *unchecked*, the run names the most common causes, and it is checked again next time. If too few checked tasks remain, the step stops and says so before any training. Results are kept in a content-addressed cache (`~/.cache/actuator/hygiene`), keyed by the task's content, its image content identity, the Harbor release and the isolation conditions; shipped seed packs (such as the bundled `termgrade` pack above) are read after your local cache so first runs of the default task set reuse the 2,707 pre-screened checks automatically. Set `cache: false` on the step to re-run every check fresh.

**Splitting the tasks.** The checked tasks are split by family (tasks the set marks as one family or category, or else tasks whose folder names share a start, stay together) into three sets: **training** tasks (the model learns from them, and the reflection model reads them), **tuning** tasks (a harness change is kept only if it does better here), and **held-back** tasks, which nothing reads until the Verdict scores them once. Before any rollout the step also says how small a change the held-back set can detect.

**Isolated offline sandbox (Linux + Docker 28+).** Every rollout batch shares one Docker bridge network created with `--internal --ipv6=false --opt com.docker.network.bridge.gateway_mode_ipv4=isolated` (verified via `docker network inspect` before any trial starts): task containers have no internet route, no IPv6, and no host gateway IP/port access. The one way out to the model is Actuator's single confined relay container (`http://actuator-relay:8080`, read-only root, all capabilities dropped, forwarding to the host capture proxy's `0600` Unix socket). The capture proxy verifies per-trajectory HMAC-SHA256 bearer tokens in constant time, enforces a strict upstream route allowlist (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/models` — blocking every vLLM control/dev route), and optionally routes through the `atif-scan` tool-call guard proxy (`--guard`). Harbor's own egress control stays active as a second layer, forced to `no-network` at container start, setup, and verifier phases (and allowlisted strictly to `actuator-relay` during the agent phase), so the verifier phase cannot reach the relay or the model. Task containers drop `MKNOD`, `NET_RAW`, `SETPCAP`, and `SYS_CHROOT`, enforce `no-new-privileges:true` with pids and memory limits, strip host environment variables to a minimal allowlist, and statically refuse task Compose files that add extra services, networks, published ports, host mounts, privilege escalation, or `environment/` symlinks. Two honest boundaries remain:

- **One-time harness pre-baking:** Installing a pinned harness release into a task image runs once on the host under Harbor's host-name allowlist (distro package mirrors, GitHub, and npm or PyPI — never arbitrary internet), with the same container hardening, and is then verified in a `--network none` container before rollouts reuse it.
- **Same-batch trials:** Concurrent attempts in one batch share that batch's isolated internal bridge network (a documented cross-trial residual; containers drop `NET_RAW` and Harbor restricts egress to `actuator-relay`).

**Pinned, pre-installed harnesses.** Because rollout containers have no internet, each harness is installed once per task image at an exact pinned release and saved as a content-addressed Docker image (`actuator-harness/<name>:<key>`) that later runs reuse; rollouts only verify that the pinned version answers. All four offered harnesses ship with default pins: **Pi** `0.85.1`, **OpenCode** `1.18.30`, **Hermes** `0.22.6`, and **Codex** `0.174.0`. A recipe can pin its own exact release at the top:

```yaml
harness_versions:
  pi: "0.85.1"
```

A harness with no exact release pinned is refused before anything runs.

---

## 5. Read the Verdict

The last scoring step runs the agent on every held-back task several times (3 by default), once with what you started with and once with what changed, and compares the two task by task.

- **Success rate:** the share of tries that passed each task's own check, averaged over the tasks. The Verdict says *better* only when the gain holds up in a paired statistical test across tasks (a Wilcoxon signed-rank test and a 95% bootstrap interval), *worse* only when the drop does, and otherwise that it cannot tell.
- **Timeouts vs. infrastructure failures:** Timeouts are task outcomes, never dropped as infrastructure failures: when the agent runs out of time (`AgentTimeoutError`), the attempt keeps the verifier's grade on what the agent left; when the verifier runs out of time (`VerifierTimeoutError`), the attempt scores `0.0`. Both count in every score and are marked `ok=False`, so they are never trained on. True infrastructure failures (Docker, a container, the model server, or the capture proxy failing before a score) are excluded from scores (never counted as `0.0` — including in effort-frontier arms), keep the Verdict indeterminate, and are reported honestly with their exact counts.
- **Cost per task** (output tokens, tool calls, time) is compared only on tasks solved on every try both before and after, and only when there are at least 10 of them: a task the agent now solves can take longer than one it gave up on, so comparing all tries would mislead.
- **Behavior check:** whether the agent got stuck repeating the same tool call, kept compacting its context in a loop, or wrote broken tool calls.

`actuator explain RUN` prints all of it (`--plain` in sentences, `--json` for scripts). The Verdict is advisory by default; with `--strict-gate`, a run whose agent got worse, failed the behavior check, or had tries fail on this computer blocks its export and exits with code 2.

### What each change did (both, in turns)

When the run improved the harness and trained the model, the Verdict also scores the combinations on the same held-back tasks:

| | Original model | Trained model |
| --- | --- | --- |
| **Original harness** | where it started | the trained model alone |
| **Improved harness** | the harness change alone | what you get |

It then says what each change added on its own, and whether the model's training added more with the improved harness than with the original. Both `recipes/catalog/harness/coopt-alternating.yaml` and the one-command / Studio co-optimization routes (`actuator train --coopt alternating` and Studio **Setup → Agent Tasks → Both**) run a matched-budget weights-only comparison arm (`run_matched_budget_arm: true`, training the model alone on the same total rollouts), so `synergy_over_best_single_lever` is honestly measured against equal rollouts rather than a smaller arm. In a custom recipe that sets `run_matched_budget_arm: false`, the extra training run is skipped and no synergy figure is reported. If no harness change passed the tuning tasks, the Verdict says the harness stayed as it was and only the model changed.

### The reasoning setting

Many models can reason before answering, or not, or at a chosen effort. An adapter learns at the setting it was trained at, and adapters trained at a high reasoning setting can score below the original model when used at a lower one. So Actuator trains at the setting the recipe declares (`training.enable_thinking`; the recipes turn thinking off), records `trained_reasoning` and `evaluated_reasoning` in receipts, delivery bundles, and Hugging Face Hub model cards, judges both models at the trained setting by default, and warns in the Verdict, in `actuator explain`, and on the Export screen whenever an adapter is judged at another setting. Use the adapter at the setting it was trained at.

### Judge again later, or on other tasks

```bash
actuator eval runs/harness-adapter-local-1gpu --harness pi \
  --eval harbor:harness-hub/termgrade-train-harbor \
  --against Qwen/Qwen3-4B --out runs/judged-again
```

Requires Linux with Docker 28+. The candidate can be a run folder, its exported delivery bundle, an adapter, or a harness patch folder. `--k-attempts N` sets the tries per task (default `3`), `--reasoning-effort off|on|low|medium|high|xhigh` judges both models at an explicit setting (with a mismatch warning if it differs from `trained_reasoning`), `--effort-frontier full` also scores both at low and high effort, and `--llm-url` names a model server you started. On an NVIDIA card Actuator starts vLLM and loads the adapter itself. On a CPU-only Linux host, name a server that serves the original model under the name given to `--against`: that is enough to judge a harness patch, and to judge an adapter the server must also load adapters (vLLM with LoRA enabled). Pre-spend platform, harness-pin, and endpoint checks run before any tasks are fetched, and `SIGTERM` / Cancel cleans up task containers, networks, and any managed vLLM server cleanly. The Verdict is written to `harness_verdict.json` in `--out`, and `--strict-gate` exits with code 2 when the agent got worse, failed the behavior check, or had tries fail on this computer.

---

## 6. In the App

In the desktop app or `actuator ui`, choose **New Training Run**, then the **Agent Tasks** tab beside **Examples & Files**.

- **Platform check:** On macOS and Windows, **Agent Tasks** and **Judge on Another Test** (when a harness is named) display a plain notice that agent tasks run only on Linux with Docker 28 or newer and disable **Start**. Connect to a Linux host via **Library → This Computer → Train on Another Computer** to run them from a Mac or Windows desktop.
- **Start from a recipe** lists the agent recipes, with whether each runs on this computer. **Use** fills the form from it; click **Customize blocks →** at any time to hand the synthesized multi-step pipeline straight to **Build a Pipeline**, or open **Build a Pipeline** directly from the sidebar.
- **Tasks:** a Harbor task set by its owner/name, or **Choose Folder…** for your own.
- **Agent harness:** Pi, OpenCode, Hermes or Codex.
- **What to improve:** **The Model**, **The Harness**, or **Both** (which also trains the model alone on the same rollout budget for an honest synergy Verdict). On a Linux computer without an NVIDIA card the app starts on **The Harness**, the way that runs there.
- **How** (to improve the harness): **Rewrite Instructions** (GEPA) or **Teach Skills** (SkillOpt).
- **Reflection model**, with its server's address if it is not the usual one, and **Safety guard**.
- **Held Back for the Verdict** is always on for agent tasks.

**Before This Can Run Here** lists anything still missing, each with its fix: an add-on to install (**Install All Agent Add-ons…** installs the **Agent Harness Suite** in one go), Docker not installed or not running (**Check Again** once it is), the reflection model or its key, a model server that is missing or serves another model, or a harness with no pinned release. **Start Training** stays off until the list is empty.

While it runs, the **Training** stage lists each step, with how many tasks were set aside or could not be checked, and whether a harness change was kept. The **Verdict** stage shows the success rate before and after, the task tally, cost per task, the behavior check, the grid of what each change did, native SVG charts (**Arm Progression**, **Solve Rate by Output Token Budget**, and **Effort Frontier** whenever measured), and the reasoning setting it was trained and judged at, with the warning when they differ. **Export** shows the improved harness as a diff (**Copy Changes**), the trained adapter, a collapsible **Bundle Contents** SHA-256 table, and one-click **Download Bundle (.zip)** (refusing download with a clear integrity alert if any file changed after sealing). **Judge on Another Test** judges an agent run on another task set, with its own **Reasoning setting**.

### Build a Pipeline (Visual Block Canvas)

Choose **Build a Pipeline** in the sidebar to snap modular transformation blocks together visually or start from any preconfigured recipe:

- **Visual Blocks | YAML:** Load any multi-step `steps:` recipe directly into editable cards grouped by canonical stage (`0 Prep & Data`, `1 Train & Refine`, `2 Behavioral Surgery`, `3 Compose`, `7 Verify & Deliver`), switch freely to raw YAML, or pick any linear `stages:` or single-stage catalog recipe in YAML mode.
- **Live compatibility, order, and readiness checks:** Every edit validates in real time without loading weights, showing per-card **Ready**, **Order**, **Note**, or **Blocked** badges and a one-click **Fix Order Automatically** action whenever a step references an upstream block placed below it. Refusal removal (`abliterate`) stays locked unless enabled in **Settings → For Experts**.
- **Train Again:** Rerunning a finished pipeline preserves its recipe blocks, comments, and reflection-model overrides automatically.

---

## 7. Combine Adapters

Adapters trained for different harnesses (or tasks) can be joined into one, without loading the base model:

```bash
# One adapter for several harnesses: ranks stacked side by side, each scaled by --weight (default 0.5)
actuator merge --super-adapter runs/pi/export-adapter runs/opencode/export-adapter --out runs/both

# A weighted blend: exact (cat, the default) or compressed to a smaller rank (svd)
actuator merge --lora-soup runs/a/export-adapter runs/b/export-adapter \
  --weights 0.7 0.3 --method svd --svd-rank 32 --out runs/blend
```

Composing needs PyTorch (`[cuda]`, `[mlx]` or `[trl]` installs it). Each writes the joined adapter and `adapter_composition.json` to `--out` (`--json` prints the summary); `--super-adapter` also reports how alike the adapters are and warns when they overlap. A plain average of the adapters' matrices (PEFT's `linear`) is refused, because it mixes one adapter's halves with the other's and adds terms neither adapter learned. Adapters of different base models, DoRA adapters, rsLoRA adapters, a mix of 4-bit and 16-bit adapters, adapters marked for different tenants or groups (`--acl-scope`), or a total rank past `--max-lora-rank` are refused before anything is written. In a recipe, a `super_adapter` or `lora_soup` step can tune the blend's weights on the tuning tasks (`tune_weights_on_dev: true`), as the two-harness recipe does, and the joined adapter carries the reasoning settings of the adapters it came from.

---

## 8. Export the Bundle

A harness run ends by packaging what changed into `RUN/bundle/`:

- `adapter/`: the trained adapter, its model card tagged `harness-adapter` and carrying the reasoning setting it was trained at;
- `harness_patch/`: the changed harness files, `patch.diff` and what was changed;
- `verifiers/manifest.json`: which tasks were checked, set aside, and held back;
- `verdict.json` and `receipt.json`: the Verdict and the run's record;
- `bundle_manifest.json`: a SHA-256 digest of every file, the access tag, and a summary of the Verdict.

Copy it elsewhere, or mark it for a different audience (`public`, `org`, `tenant:<id>` or `group:<id>`):

```bash
actuator export runs/coopt-alternating --bundle --acl-scope org --out shipped
actuator export runs/harness-only-gepa --harness-patch --out shipped-harness
actuator explain shipped/bundle       # verifies bundle_manifest.json digests and prints the Verdict
```

`actuator explain` works directly on exported delivery bundles (a folder holding `bundle_manifest.json`, or `bundle_manifest.json` itself) in addition to run folders and searches, checking every file's SHA-256 digest and `bundle_sha256` before rendering the Verdict (`--plain`, `--md`, or `--json`).

To use an improved harness, replace your agent's files (`system_prompt.md`, `skills/`, `tool_rules.yaml`, `compaction_config.json`) with the copies in `harness_patch/`; `patch.diff` shows each change. To use the adapter, load it beside its base model as any LoRA adapter, at the reasoning setting it was trained at.

---

## 9. From Python

```python
import actuator

# The same steps as the command line (Linux + Docker 28+)
run = actuator.train(
    data="harbor:harness-hub/termgrade-train-harbor",
    model="Qwen/Qwen3-4B",
    harness="pi",                          # "pi" | "opencode" | "hermes" | "codex"
    harness_opt="gepa",                    # improve the harness: "gepa" | "skillopt"
    reflection_model="claude-sonnet-5-5",
    # coopt="alternating",                 # or both, in turns (includes matched-budget arm)
    out="runs/pi-harness",
)
print(run.verdict.summary)

# Or a ready-made recipe
run = actuator.run("harness/harness-only-skillopt")

# Package what changed
run.export(bundle=True, out="shipped")

# Judge a run folder, delivery bundle, adapter, or harness patch in a harness
verdict = actuator.evaluate(
    "runs/pi-harness",
    data="harbor:harness-hub/termgrade-train-harbor",
    harness="pi",
    against="Qwen/Qwen3-4B",
    out="runs/judged",
    # reasoning_effort="off",              # default: recorded trained_reasoning; warns on mismatch
    # effort_frontier="full",              # optional low/high effort comparison
)
print(verdict.status, verdict.summary)

# Combine adapters
actuator.merge(mode="super_adapter", adapters=["runs/pi/export-adapter", "runs/opencode/export-adapter"], out="runs/both")

# Load captured traces across 8 formats, run localized single-turn repair, or offline SkillOpt-Sleep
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

`actuator.evaluate(..., harness=NAME)` runs the exact same `judge_in_harness` path as `actuator eval --harness`: it resolves run folders, exported delivery bundles, adapters, and harness patches; automatically starts vLLM and loads the adapter on Linux + NVIDIA (or uses `llm_url`); runs pre-spend platform, harness-pin, and endpoint refusals; and supports clean `SIGTERM` cancellation, `k_attempts`, `reasoning_effort`, `effort_frontier="full"`, `harness_patch`, and `strict_gate=True`. To score rollouts you already collected without starting containers, pass `base_rollouts` and `candidate_rollouts` (and optional `effort_frontier_arms`).

---

## 10. Local Capture Proxy, Offline Trace Repair, MLX Harness RL & Opt-In Co-Opt Blocks

### Standalone 4-Dialect Capture Proxy (`actuator proxy`)

Record sessions from any agent you already run — across **OpenAI Chat Completions**, **OpenAI Responses**, **Anthropic Messages**, and **Google Gemini** (`alt=sse` and JSON) — into a local, `0600`-permissioned SQLite WAL store with unconditional pre-write secret redaction, per-request DNS-pinned SSRF protection, a default-deny route allowlist, and optional `--guard` (`atif-scan`) enforcement:

```bash
pip install "actuator-train[proxy]"
actuator proxy start --upstream http://127.0.0.1:8000 --db runs/proxy/traces.sqlite --acl-scope org
actuator proxy status --db runs/proxy/traces.sqlite
actuator proxy export --db runs/proxy/traces.sqlite --format jsonl --out runs/proxy/traces.jsonl
actuator proxy inspect --db runs/proxy/traces.sqlite --limit 10
```

Whenever a request or response body, URL, or header requires secret redaction or exceeds the body cap, captured `prompt_token_ids`, `completion_token_ids`, and `logprobs` are dropped so redacted secrets can never survive in token-ID form.

### Localized Single-Turn Trace Repair & Offline SkillOpt-Sleep

`actuator.load_traces()` auto-detects 8 trace formats (`proxy_sqlite`, `proxy_jsonl`, `atif`, `sitrep`, `claude_code`, `codex`, `opencode`, `pi_hermes`) while intersecting session ACL scopes and fail-closed `weight_eligible` flags:

- **`trace_repair` → `trace_sft` (`recipes/catalog/harness/proxy-trace-repair.yaml`):** Localizes each failing assistant turn (backtracking from tool errors to the preceding assistant turn), rewrites that single turn with a reflection model, verifies the continuation (`verification_mode: verified` by default), and writes TRL/MLX-native conversational `prompt`+`completion` JSONL so SFT applies zero loss to the student prefix and trains strictly on the rewritten turn (capped at `<=400` repaired and `<=50` passing rows).
- **`skillopt_sleep` (`recipes/catalog/harness/sleep-skillopt-offline.yaml`):** Clusters recurring failure signatures across offline traces with strict `train`/`dev`/`test` isolation and benchmark-hint leakage scanning, proposing bounded 300–1500 token updates under `skills/` behind the Semantic Floor and dev promotion gate (runs on Linux, macOS, or Windows with no Docker required).

### Native Apple Silicon MLX Harness-Adapter RL & Relative Group Judge

- **Apple Silicon MLX (`recipes/catalog/harness/mlx-harness-adapter-mac.yaml`):** Runs clipped GRPO on 4-bit affine LoRA adapters (`quantization: affine4|4bit|8bit`) natively on Apple Silicon unified memory with chunked LM-head log-probabilities (`mx.checkpoint`), zero-copy base-reference KL via adapter toggling (refusing DoRA), and non-container local `env:*` rollouts (no Docker required).
- **Position-debiased relative group judge (`judge:group:<model>`):** Scores groups of completions jointly across circular permutations to cancel ordering bias. Compatibility checks run pre-spend to refuse same-family Policy/Verdict judging and prevent stacking `judge:group:` with efficiency shaping without a deterministic verifier.

### Opt-In Modular Co-Optimization Blocks (`actuator/harness/blocks/`)

Five research co-optimization blocks ship as independent, pure-stdlib, opt-in modules (`enabled=False` by default, zero overhead when omitted): `GUARD` (directional regret, soft-HURT guardrail, and rejection ledger), `RRSI` (annealed exploration budget, stall redirect, overfit critic, and harness pruner), `Brightendata` (4-stage static → counterexample → paired-verify → noise-calibrated dev rule gate), `CoEvo-RSI` (training-only failure attribution with grader-verdict isolation), and `EDG` (minimal-harness ablation adapter).

---

## 11. Stage-1 On-Policy Distillation and Weight-Memory Consolidation

Actuator exposes four composable Stage-1 on-policy distillation blocks (`sdft`, `sdpo`, on-policy `distill`, and `mopd`) backed by TRL `>=1.19,<1.20` — runnable either standalone (`actuator train` / single-stage YAML) or as steps inside a `steps:` pipeline alongside `company_brain` and `eval_heldout`:

| Block / Goal | Trainer & Teacher | Hardware | Starter Recipe |
| --- | --- | --- | --- |
| **`sdft`** (`--goal self-distill`, `sdft`) | TRL `SDFTTrainer` with `teacher_model_kind: ema\|base\|live` + optional `SKALD` abstract skill-card teacher views (`$company_brain_skills`) | 1× 24 GB NVIDIA CUDA GPU (no Docker) | `harness/company-brain-sdft-skald`, `distill/self-distill-1gpu` |
| **`sdpo`** (`--goal sdpo`) | TRL `SDPOTrainer` on verifiable rewards, built-in environments, or environment feedback with `teacher_model_kind: ema\|base\|live` and optional `SKALD` | 1× 24 GB NVIDIA CUDA GPU (no Docker) | `distill/sdpo-verifiable-math-1gpu` |
| **On-policy `distill`** (`training.distill_on_policy: true`) | TRL `DistillationTrainer` (chunked divergence loss) with single `teacher_model` or named `teacher_models` (`teacher_id` routing) + optional `Uni-MOPD` merge init | 1× 24 GB+ NVIDIA CUDA GPU | `distill/uni-mopd-local-1gpu` |
| **`mopd`** (`--goal mopd`) | TRL `AsyncDistillationTrainer` with managed loopback student + teacher vLLM servers (or external `teacher_server_urls`) and runtime LoRA hot-reload | 2+ NVIDIA CUDA GPUs (16-bit weights, `actuator-train[cuda,rl]`) | `distill/mopd-async-2gpu` |

### Weight-Memory Consolidation (`sdft` + `SKALD`)

Chain a Stage-0 `company_brain` (`mode: brightendata`) step into a Stage-1 `sdft` step via `dataset: "$company_brain"` and `skald_skill_cards_dir: "$company_brain_skills"` (`recipes/catalog/harness/company-brain-sdft-skald.yaml`). Using `teacher_model_kind: base` switches off the LoRA adapter to score answers with the frozen base model (zero extra teacher VRAM), while `SKALD` validates every Markdown skill card fail-closed against symlink escapes, ACL scope widening, `weight_eligible: false`, embedded secrets, revoked documents, and benchmark/verifier hint leakage, strips explicit answers, and injects the concise procedural card into the teacher's `privileged_context` while the student learns to execute the workflow directly from the prompt alone. See [Two-Layer Company Brain](company-brain.md) for the full pipeline example.

### Verifiable-Reward Self-Distillation (`sdpo`)

`sdpo` runs single-turn on-policy self-distillation from deterministic verifiers (`environment: env:math-verify`, `reward: ...`), environment feedback (`include_environment_feedback: true`), or `SKALD` skill cards (`skald_enabled: true`, optional `skald_advantage_gate: true`). With `teacher_model_kind: ema` (the default), the moving-average LoRA teacher is kept isolated from exports and persisted as `teacher_ema.safetensors` inside checkpoints for clean resume. Because `SDPOTrainer` is single-turn, pairing `sdpo` with external multi-turn harnesses (`--harness`) is refused pre-load — use `grpo` or `harness_adapter` for multi-turn container rollouts.

### Multi-Teacher Local On-Policy `distill`, `Uni-MOPD` Warm-Start & Async `mopd`

- **Multi-teacher routing (`teacher_models`):** On-policy `distill` and `mopd` accept a named map (`teacher_models: {general: ..., reasoning: ...}`) routed per row by a `teacher_id` dataset column (every split is validated pre-train against the declared map keys).
- **Training-free `Uni-MOPD` warm-start (`uni_mopd_init_adapters`):** Pass two or more compatible specialist LoRA adapter directories before on-policy `distill` or `mopd`. Actuator validates base model, pinned revision, and ACL scope purely from metadata before loading weights, then merges them on CPU via exact task-vector `svd` (default, projecting to `uni_mopd_target_rank` or `lora.r`) or `cat` (`linear` is refused).
- **Multi-server async `mopd` (`>= 2` NVIDIA CUDA GPUs):** Requires 16-bit weights (`quantization` omitted), `training.use_vllm: true`, `training.vllm_mode: async`, and `engine: actuator|trl` (cleanly refused on `< 2` GPUs, CPU, macOS/MLX, `use_liger_kernel: true`, or `unsloth`). On 2 GPUs, GPU 0 runs the trainer while GPU 1 hosts the loopback student and teacher vLLM servers with split memory budgets; on 3+ GPUs, student and teacher servers get dedicated GPUs. To use already-running teacher vLLM servers instead, pass `transform.teacher_server_urls` — Actuator probes `/health` and `/v1/models` pre-spend to verify `max_model_len` strictly exceeds the student's context length while refusing redirects and link-local/metadata hosts. Use `training.beta: 0.0` (forward KL) to consume all `trainer_args.teacher_top_k` teacher logprobs (`beta: 1.0` narrows support to the single realized token).

### Opt-In `TRSD` Trust-Region Stabilizer

Set `transform.trsd_trust_region: true` (off by default, zero runtime overhead when disabled) on `self_distill`/`sdft`, `sdpo`, on-policy `distill`, or `mopd` to bound per-sample divergence at `transform.trsd_epsilon` (default `0.5`) without extra model forward passes:

- On `SDFT` and `SDPO` with `trainer_args.distillation_mode: full_logits` or `topk_logits`, sequences whose divergence exceeds `trsd_epsilon` project the teacher distribution onto the exponential-family geodesic (`reverse_kl`, `forward_kl`, or `hellinger`), leaving sequences within the trust region bit-for-bit unchanged.
- On `sampled_token`, chunked `DistillationTrainer`, and packed `AsyncDistillationTrainer`, `TRSD` applies detached per-sequence (or per-packed-segment) divergence damping `min(1.0, epsilon / max(D_i, 1e-8))` without materializing full vocabulary logits (`trsd_divergence: hellinger` is refused on `sampled_token` and chunked/async modes).
- Optional `transform.skald_tilt_init > 0.0` applies annealed exponential tilting to teacher logits under `full_logits`/`topk_logits` (refused under `sampled_token`).

# Python SDK, HTTP API & Automation

Every capability in the Desktop App and CLI is also available as a clean Python SDK, a typed FastAPI + SSE HTTP server, and structured CLI JSON output for CI pipelines and coding agents.

---

## 1. Python SDK (`actuator.train`, `actuator.run`, ...)

Install the `actuator-train` distribution (with `[cuda]` or `[mlx]`) and import `actuator` directly. The Python SDK invokes the exact same recipe builder and single-process training + Verdict pipeline as the CLI:

```python
import actuator

# Train directly from local data or a Hugging Face dataset
run = actuator.train(
    data="my-data.jsonl",
    model="Qwen/Qwen3-4B",
    preset="balanced",        # "fast" | "balanced" | "best" | "low-memory"
    eval_mode="fast",         # "fast" | "strict" | "judge:<model>" | "none"
    # engine="unsloth",      # optional; by default the one for this computer (actuator on NVIDIA, mlx on a Mac)
    # preserve_kl=0.05,      # optional KL anchor to the original model (NVIDIA GPU; not applied on a Mac yet)
    out="runs/support-bot",
    overwrite=True,
)

# Read the structured Before/After Verdict
print(run.verdict.status)     # "improved" | "held" | "inconclusive" | "regressed" | "generation_warning" | "not_evaluated"
print(run.verdict.summary)
print(run.verdict.samples)    # held-out examples: prompt, original and trained greedy replies, reference

# Chat programmatically
reply = run.chat("What is your return policy?")
print(reply)

# Export to auto-judged GGUF + Ollama
export = run.export(
    gguf="q4_k_m",
    imatrix=True,
    # ollama="support-bot",  # with Ollama installed, also add the model to it
    out="runs/support-bot-gguf",
)
print(export.files)
```

### Running a YAML Recipe or Transform from Python

```python
import actuator

# Run any catalog or custom YAML recipe
run = actuator.run("recipes/catalog/sft/qwen3-4b-qlora.yaml")

# Evaluate any trained LoRA adapter or merged checkpoint against its base model
verdict = actuator.evaluate(
    model="runs/support-bot",  # the run's folder, or any saved model or LoRA adapter folder
    against="Qwen/Qwen3-4B",
    data="heldout.jsonl",
)

# Merge or remove refusals with automatic Verdict (merge needs the [merge] extra and the models
# its YAML names; abliterate needs heretic's environment: sh scripts/install.sh --source . --with-heretic)
merged = actuator.merge("examples/merge/merge-slerp-qwen3-8b.yaml", out="runs/merged")
ablit = actuator.abliterate("Qwen/Qwen3-8B", out="runs/abliterated")
```

---

## 2. Local FastAPI + SSE Server (`actuator serve`)

Drive Actuator from any language (TypeScript, Go, Rust, Python, curl) over its local HTTP API:

```bash
actuator serve --host 127.0.0.1 --port 8765
```

Key endpoints (full OpenAPI specification in [docs/api/job-api-v0.yaml](api/job-api-v0.yaml)):

- `POST /v0/train/preview` — In-process recipe & memory-fit preview, without training
- `POST /v0/uploads` — Binary `multipart/form-data` file upload (JSONL, CSV, Parquet, PDF, DOCX)
- `POST /v0/jobs` — Start an isolated GPU training, export, or strict-eval job
- `GET /v0/events` & `GET /v0/jobs/{id}/stream` — Real-time SSE stream of metrics, logs, and status
- `GET /v0/jobs/{id}/explain` — Structured Verdict and receipt JSON
- `POST /v0/chat/stream` and `POST /v0/chat/compare/stream` — Streaming SSE chat, and Compare Chat (trained beside original)
- `POST /v0/addons/{name}/install` — Install an add-on (the Training Engine, Model Merging, Refusal Removal, vLLM Quantization, ...) with live SSE progress
- `GET /v0/doctor` — Hardware, VRAM, and installed extras report

---

## 3. Scripts, CI Gates & Exit Codes

`actuator explain`, `doctor`, `chat`, `eval`, `recipes list` and `train --dry-run` print JSON with `--json`, and every command exits with one of these codes:

| Exit code | Meaning |
| --- | --- |
| `0` | Success (training completed; with `--strict-gate`, Verdict passed) |
| `2` | Refused (invalid recipe/inputs), or blocked by `--strict-gate` (a significant regression, or greedy replies that failed the loop and clean-ending checks) |
| `3` | Unexpected runtime crash (traceback printed so tool errors are never disguised as policy refusals) |
| `4` | `actuator search` finished, but its result is indeterminate |

Example CI check that trains, enforces a strict export gate, and writes machine-readable Verdict JSON:

```bash
actuator train data/support.jsonl \
  --model Qwen/Qwen3-4B \
  --eval strict \
  --strict-gate \
  --out runs/ci-candidate

actuator explain runs/ci-candidate --json > verdict.json
```

---

## 4. Machine-Readable Reference for Coding Agents (`actuator agent-docs`)

Working with Claude Code, Codex, Cursor, or another coding agent? Print a compact, token-efficient reference of all Actuator commands, recipe fields, and SDK calls directly to stdout:

```bash
actuator agent-docs
```

---

## 5. Adaptive Long-Context Router (`LongContextConfig`, `LongContextClient`)

`LongContextClient` is a stdlib-only OpenAI-compatible client (works with vLLM, `llama-server`, Ollama, or hosted endpoints) supporting four execution modes (`mode="auto"`, `"direct"`, `"hybrid"`, and `"native_repl"`) and three named presets (`LongContextConfig.preset_names()`):

- `mode="auto"` *(default on `LongContextConfig`)*: routes automatically to `direct` when the estimated prompt fits inside `native_context_tokens` and switches to `hybrid` when it exceeds `native_context_tokens`.
- `mode="direct"`, `mode="native_repl"`, `mode="hybrid"`: explicitly force one execution strategy regardless of prompt length.

**What the model's code can reach (`hybrid` and `native_repl`).** In `mode="hybrid"` and `mode="native_repl"`, and in `mode="auto"` whenever the input is estimated above `native_context_tokens` (where it switches to `hybrid`), the client runs Python that the model wrote, in a separate Python process on your computer, under your user account. Before it runs, the code is checked for blocked attribute names and for changes to Python's built-ins; the process starts without your environment variables, in a temporary folder that holds only the document, with limits on CPU time, open files and the size of files it writes (on macOS and Linux; on memory too, on Linux), and it is killed after `repl_timeout_sec`. These checks run inside Python, and the process is not an operating-system sandbox such as a container: code that gets past them can do anything your account can, including reading, changing or deleting your files and using the network. The document you pass in can steer what the model writes, so an untrusted document can lead it to write harmful code. Use these modes only with models and documents you trust; `mode="direct"` runs no code.

| Preset | Mode & Turn Limit | Description |
| --- | --- | --- |
| `direct` | `mode="direct"`, `max_turns=1` | Pure single-pass completion with zero tools |
| `native_repl` | `mode="native_repl"`, `max_turns=4` | Sends the full prompt natively on turn 1 with an optional sandboxed read-only Python REPL over `CONTEXT` |
| `hybrid` | `mode="hybrid"`, `max_turns=8` | Externalized `CONTEXT` with `<archive_search>` snippets and sandboxed read-only Python REPL for multi-million-token documents |

```python
from actuator import LongContextClient, LongContextConfig

# Full prompt natively + optional read-only Python calculator for tables, dates, and math
cfg = LongContextConfig.preset(
    "native_repl",
    base_url="http://127.0.0.1:8000",
    model="Qwen/Qwen3-32B",
    max_turns=6,  # override any config knob
)
client = LongContextClient(cfg)
result = client.ask(document_text, question="Compute the total year-over-year percentage change.")
print(result.answer, result.mode, result.python_calls)

# For multi-million-token archives, switch to the hybrid preset (or pass mode="auto" to route by native_context_tokens)
hybrid_client = LongContextClient(
    LongContextConfig.preset("hybrid", base_url="http://127.0.0.1:8000", model="Qwen/Qwen3-32B")
)
archive_result = hybrid_client.ask(very_long_archive, question="Find the final transfer reference code.")
```

**When `hybrid` finds nothing, read the whole document once.** Set `server_context_tokens` to your server's real maximum context (for vLLM, its `--max-model-len`). It is separate from `native_context_tokens`, which is where reading the whole document is trusted, not what the server accepts. When a `hybrid` run ends without an answer (an empty reply, or one holding "not found", "unanswerable", "I don't know" or "I'm sorry I can't find"), the whole prompt plus `max_tokens` fits in `server_context_tokens`, and the document is given apart from the question (`ask(document, question=...)`, or `context_text=`), the client asks once more with the whole document and asks the model to quote the sentence that states the answer. That answer is used only if every quote is in the document (never the question) word for word (ignoring case, punctuation and the words "a", "an" and "the") and the answer sits inside a quote that says more than the answer itself; otherwise the "not found" stands. `result.native_fallback` says what happened: `None` (no second pass), `"accepted"`, `"rejected: ..."` or `"failed: ..."`. Left unset (the default), nothing changes. The second pass reads the whole document, so give `timeout` room for that.

```python
# Trust whole-document reading up to 32K tokens; the server was started with --max-model-len 131072
cfg = LongContextConfig(
    base_url="http://127.0.0.1:8000",
    model="Qwen/Qwen3-32B",
    native_context_tokens=32_768,
    server_context_tokens=131_072,
    timeout=1800,
)
```

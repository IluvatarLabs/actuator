# Examples

Every runnable example in this repository, what it shows, how long it takes and
what it refuses. Run them from the repository root with Actuator's environment
active (`source actuator-env/bin/activate` after the README's install). All but
two use the 2.4M-parameter test model
`trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`, a model you name, or no model at
all, and what runs on the test model says nothing about model quality. The two are
[`anchored-dpo-loss.yaml`](../recipes/examples/anchored-dpo-loss.yaml) and
[`anchored-sft-loss.yaml`](../recipes/examples/anchored-sft-loss.yaml), on
Qwen2.5-0.5B-Instruct. Neither declares its loop's gains, so each first calibrates them, and
run as pasted either can stop there: exit 2 and one sentence, which the run folder keeps,
with the reason and the last check's reading, in `refused.txt`, beside the calibration's
audit under `calibration/`. Nothing is trained or exported, and there is no receipt. They
have no row below; their headers say what each loop steers on.

Times are one run each on the CPU of an Apple M5 Pro (48 GB), with the test model
already downloaded.

The one-command journeys (the `unsloth` and `mlx` engines, judging on your
held-out rows, GRPO with vLLM and your own reward functions, `--gpus N`, export to
Ollama and the other formats, sharing, stop and resume, tracking, reward
models, tools in RL, merging, refusal removal) have no example file: `actuator train
DATA` writes the training journeys' recipes (with Actuator's own engine on an NVIDIA GPU,
`mlx` on an Apple Silicon Mac where it can, `trl` otherwise, and `unsloth` only when you add
`--engine unsloth`), the others are one command each, and
[docs/usage.md](../docs/usage.md) has one short section per journey. They
are tested on Linux with NVIDIA GPUs; the `mlx` engine's have not yet been run on a
Mac. The recipes below are hand-written and gate on the probe packs they name, which stay
available by name beside the default, `heldout`; `grpo-tiny.yaml`'s
`transform.reward` is a probe pack, one form of the reward grammar
(`<pack>`, `trl:<name>`, `<path.py>:<fn>`).

## Recipes (`actuator run <recipe> --out <new dir>`)

| File | What it shows | Time | What it refuses |
|---|---|---|---|
| [`recipes/examples/guard-sft.yaml`](../recipes/examples/guard-sft.yaml) | A stock TRL SFT run under a `nan_halt` guardrail with a `format-invariants` gate; the receipt certifies the gate (11/64 → 12/64) and reports the property `UNMEASURABLE` at 64 items. | 16 s, exit 0 | Nothing in this run; `actuator validate` on it lists what it checks without a model and what needs a live run. |
| [`recipes/examples/anchored-dpo.yaml`](../recipes/examples/anchored-dpo.yaml) | DPO with a bounded feedback loop on a preservation measurement (hidden-state drift on `gsm8k-mini`), held at `guard`. | 9.4 s, exit 0 | Active feedback: the drift sensor is not qualified on this model, so the loop records and applies nothing. `gsm8k-mini` scores 0/64 on the original, so that property is `UNMEASURABLE`, never "preserved". |
| [`recipes/examples/kto-tiny.yaml`](../recipes/examples/kto-tiny.yaml) | KTO through TRL's own `KTOTrainer` on the DPO pairs, unpaired (chosen desirable, rejected undesirable) and shuffled by the run's seed, under a `nan_halt` guardrail; the gate certifies (`format-invariants` 11/64 → 12/64). | 14.1 s, exit 0 | A per-device batch below 2 (KTO's loss pairs rows within a batch). |
| [`recipes/examples/orpo-tiny.yaml`](../recipes/examples/orpo-tiny.yaml) | ORPO through TRL's own `ORPOTrainer` on the DPO pairs, with no reference model; the gate certifies (11/64 → 12/64). | 15.2 s, exit 0 | Rows without preference pairs, before the model loads. |
| [`recipes/examples/grpo-tiny.yaml`](../recipes/examples/grpo-tiny.yaml) | GRPO through TRL's own `GRPOTrainer` on `tiny-grpo.jsonl`, each sampled completion rewarded by `format-invariants`' rubric against the row's `check`, in groups of two (`trainer_args: {num_generations: 2}`, since a step samples two answers); the gate is on another pack, `gsm8k-mini`, which the test model scores 0/64, so it reports `INDETERMINATE`. | 20.0 s, exit 0 | A `transform.reward` that names no shipped pack; rows the rubric cannot grade; a group of completions below 2. |

## Search specs (`actuator search <spec> --out <new dir>`, needs the `[search]` extra)

| File | What it shows | Time | What it refuses |
|---|---|---|---|
| [`recipes/searches/search-guard-sft.yaml`](../recipes/searches/search-guard-sft.yaml) | Three trials of `guard-sft.yaml` over `budget.steps`, ranked on 32 development items, the best re-run with two more seeds, then judged once on 32 unseen items against the base recipe; `search.json` records the split, the budget curve and an 8-gram contamination check. | about 25 s for four runs (a trial that repeats the base recipe's own setting, or another trial's, is answered from the record and not run again), exit 2: `NOT_QUALIFIED` (the chosen run scored 7/32 on the unseen items, the same as the base recipe) | Calling a run "best" when its unseen-item interval does not beat the base recipe's. |

## Scripts (`python examples/<file>`)

| File | What it shows | Time | What it refuses |
|---|---|---|---|
| [`native_workflow_demo.py`](native_workflow_demo.py) | The native journey with control omitted: `prepare` writes two one-step stock-TRL stages and their held-out evaluator, `actuator run-workflow` qualifies them against the original model, `consume` reloads the selected artifact. Commands in the [native workflow guide](../docs/native-workflows.md#run-the-small-native-example). | 15.7 s for snapshot + prepare + run-workflow + consume, exit 0 | An existing `--output` directory (`prepare` never reuses one). |
| [`import_native_run.py`](import_native_run.py) | The script form of `actuator import-native-run`: pins a finished run into a workflow without rerunning it; JSON on stdout. | 0.2 s on the demo's output, exit 0 | Missing paths, an existing `--output`, an artifact overlapping its input model. |
| [`contract_run.py`](contract_run.py) | A simulated run driven only through the host contract: warm excitation, shadow, audited promotion to active, a guardrail breach that halts and rolls back to a checkpoint. Overwrites `examples/out/contract_run.jsonl` (git-ignored). | 0.7 s, exit 0 | — |
| [`synthetic_run.py`](synthetic_run.py) | The stdlib kernel alone on a synthetic plant: PRBS identification, the plant-ID gate (passes on the excited plant; the same plant without excitation fails it, K_snr = 0), retuning as the plant gain drifts, a quality cliff that triggers halt and rollback. No torch. | 0.1 s, exit 0 | Controller authority without identification evidence: the unexcited copy fails the gate. |
| [`guard_my_run.py`](guard_my_run.py) | One `attach()` line on a stock TRL `SFTTrainer` with a NaN fault injected. Without `--guard` the guardrail is in shadow: it records the fault and the weights end non-finite. With `--guard` it prevents the poisoned update and halts the run. | 6.1 s (shadow), 5.6 s (`--guard`), exit 0 | With `--guard`, the optimizer step on non-finite gradients. |
| [`anchored_dpo.py`](anchored_dpo.py) | The anchor tier in code: `ActuatorDPOTrainer` adds the anchor term to TRL's loss in one backward; the feedback loop runs in shadow, then an audited mid-run move to `guard`. `--out` picks the output directory. | 9.3 s, exit 0 | — |
| [`packs_smoke.sh`](packs_smoke.sh) | `init probe-pack`, `init controller-preset` and `packs list`, with every exit code checked. | Not timed. | A pack manifest that claims a capability nothing can verify. |
| [`squad_json_baseline.py`](squad_json_baseline.py) | Measures an untouched model on the `squad-json-mini` pack through native Transformers generation. Run as a module: `python -m examples.squad_json_baseline --model <local snapshot> --device cpu --output <file>`. | 8.5 s with the test model on CPU (score 0.0: the test model cannot extract), exit 0 | — |
| [`native_grpo.py`](native_grpo.py) | Stock TRL GRPO under `attach()` with the `nan_halt` guard. | Not timed: it needs your own JSONL with `prompt` messages and an `answer` column, and none ships in `examples/data/` (`tiny-grpo.jsonl` carries `check`, not `answer`). | A dataset without `prompt` and `answer` columns. |
| [`tail_sft.py`](tail_sft.py) | TailSFT filtering inside TRL's SFT trainer, as a library module with no command line. | Not timed (nothing to run). | — |

`examples/data/` holds the inputs these use: `tiny-sft.jsonl` and `tiny-dpo.jsonl`
(128 rows each), `tiny-grpo.jsonl` (the ten distinct prompts of `tiny-dpo.jsonl`, each
with `check: single_line`), `squad-json-train.jsonl` with its provenance file. Script output
goes to `examples/out/`, which git ignores.

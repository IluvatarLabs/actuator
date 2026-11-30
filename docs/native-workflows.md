# Native workflows with control omitted

Actuator is built to
reuse existing training, checkpoint, export, serving and evaluation machinery;
connect the artifacts and evidence; attach control only when wanted. A native
stage constructs no Actuator Host Contract (AHC) session, controller, guardrail or
DecisionRecord.

## The user journey

Use `actuator run-workflow workflow.yaml` for a sequential workflow. Each stage
selects either an existing Actuator `recipe` or a `native` operation. A native
operation either invokes a pinned entry point in the host's Python/shell
environment or reads a pinned result from a run that already completed. Existing
research does not have to restart to become visible here.

Start from a shipped template instead of a blank file; the first command lists
what ships, the second writes one:

```sh
actuator workflow-template
actuator workflow-template native-command --out workflow.yaml
```

Templates ship with placeholder digests; fill in the real paths and resolve
every pin in one step with `actuator lock workflow.yaml --out
workflow.locked.yaml`. Lock resolves placeholders only and never rewrites a
digest you pinned yourself — a wrong hand-pinned digest fails at
`run-workflow` as an identity mismatch, which is the check working. The file
comments also give the two by-hand digest recipes (directories via
`inspect_artifact`, single files via `digest_file` — different algorithms,
not interchangeable). `run-workflow` prints the report location, each stage's
artifact/tokenizer identities with their digests, recorded native resources,
original-versus-candidate metrics against their bounds, unmet or unknown conditions,
and — only for a qualified final deployment — the `qualified.json` selection
and how to consume it. The same rendering is available later:
`actuator explain <report-dir>` re-verifies the recorded evidence digests and
the `qualified.json` binding first, and renders `MISMATCH` lines (exit 2) when
anything changed; `--json` emits the qualification document with two read-time
fields resolved on it: `report` (the directory actually read, which matters if
the report was moved) and `integrity_problems` (empty when verification
passed). Neither field is written back to disk.

## Consume a qualified selection

`qualified.json` exists only for a qualified final deployment and carries
exactly three fields: `artifact`, `tokenizer`, and `qualification_sha256`.
Consumption is three steps, in this order, from any environment that can read
the report directory — no Actuator import required:

1. **Verify the binding:** the SHA-256 of `qualification.json`'s bytes must
   equal `qualification_sha256`. A selection that does not bind its
   qualification is not a selection.
2. **Verify the bytes:** re-derive the digest of the `artifact` and `tokenizer`
   directories and compare with the recorded `sha256` fields (ordered relative
   file names + bytes; `inspect_artifact` computes it).
3. **Load exactly those bytes** in the application's own runtime. The loading
   code stays native — Actuator does not ship a generic model loader, because
   the consumer owns its runtime.

`examples/native_workflow_demo.py consume` is a worked example of the same
three steps for the local demo.

```text
original model + tokenizer + pinned inputs
   └─ native trainer → checkpoint/export M1 → native evaluator(original, M1)
        └─ if accepted: native trainer(M1) → export M2 → native evaluator(original, M2)
             └─ qualification.json + exact artifact in qualified.json
```

The trainer owns every optimization step and its checkpoint format. The evaluator
owns task execution, judging and native runtime measurement. The coordinator
checks input/evidence identities and applies the caller's acceptance bounds.
It never substitutes mini probe tasks for a project's real evaluator. A judge can
be part of native task evaluation; this does not qualify it as a fast control
sensor.

`input: previous` selects the immediately preceding accepted artifact. Evaluation
still compares with **the original model**, so cumulative degradation cannot disappear by changing
the reference after each stage. A failed or indeterminate stage stops dependent
stages. A native resumable checkpoint is admitted as checkpoint evidence and
remains indeterminate for deployment; it is not promoted to a loadable model.

## Run the small native example

The example uses two one-update stock TRL SFT runs on CPU, a held-out
Transformers next-token NLL evaluation and a separate final generation consumer.
It has no controller attachment. The tiny model and the 0.1 NLL-change tolerance
are explicitly a functional installation/handoff fixture, not useful task
quality or a scientific comparison. Do not reuse that tolerance as your task's
acceptance criterion.

From the checkout, install in a Python 3.11+ environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[trl]'
```

Acquire the pinned tiny fixture once, then prepare a new output directory:

```sh
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download('trl-internal-testing/tiny-Qwen2ForCausalLM-2.5',
    revision='4b10ebee6e13a2669155516652960f50984399fd', local_dir='examples/out/native-model'))
PY
.venv/bin/python examples/native_workflow_demo.py prepare \
  --model examples/out/native-model --output examples/out/native-demo
.venv/bin/actuator run-workflow examples/out/native-demo/workflow.json
.venv/bin/python examples/native_workflow_demo.py consume \
  --qualified examples/out/native-demo/result/qualified.json
```

Preparation writes the explicit training config, held-out workload and workflow,
with hashes calculated from the selected local inputs. Inspect those files before
running if you want to see exactly what will execute. The commands use the Python
interpreter that prepared the workflow. Repeating the example requires a new
`--output` path so earlier evidence remains intact.

The base package alone can coordinate native programs in their own environments.
`[trl]` is needed by this example's native trainer, not by the native coordinator.
Grammar-constrained **recipe** evaluation additionally uses `[grammar]`:
`python -m pip install -e '.[trl,grammar]'`. No undeclared manual package installation is
part of either journey.

## Import an existing native run

`actuator import-native-run` prepares the existing native schema from explicit
local paths. It computes the hashes and preserves the selected model/tokenizer
pair, config, data and evidence. It neither reruns the host nor infers that a
report proves deployment quality. The operator is identifying a completed native
result; the generated workflow has no evaluator and returns `indeterminate`.
The implementation is packaged (`actuator.recipes.intake`), so an installed
wheel needs no source checkout or copied helper;
`examples/import_native_run.py` is a thin caller of the same function with
JSON stdout for scripts.

```sh
actuator import-native-run \
  --host my-native-trainer \
  --input-model /models/original --input-tokenizer /models/original-tokenizer \
  --artifact /runs/completed/model --artifact-kind deployment \
  --tokenizer /runs/completed/tokenizer \
  --config /runs/completed/config.json --data /data/manifest.json \
  --evidence /runs/completed/train-summary.json \
  --output /runs/actuator-intake \
  --reason 'Completed native run; target-runtime evaluation is not yet supplied.'
actuator run-workflow /runs/actuator-intake/workflow.json
```

Use paths that actually exist on the machine running the command. The helper
refuses missing sources and an existing output directory. It never copies or
loads model weights into a trainer, but byte hashing reads the full artifacts
from storage. Reused identical model/tokenizer paths are hashed once during
preparation. For the exact generated shape—one native stage, one pinned run result
and no evaluator—the coordinator then scans each unique artifact directory once.
A reused model/tokenizer descriptor must match the freshly verified resolved
path, format, SHA-256 and ordered file list in full. Commands, evaluators and
multistage workflows retain their existing operation-boundary checks; config,
data, result and evidence files remain verified. A passive intake should
identify each supplied artifact without treating it like repeated native
execution. This is point-in-time byte verification, not an atomic snapshot
of directories that another process could mutate during the scan.

Before creating its report, the coordinator also reads any supplied native run
or evaluation result and refuses a report path that overlaps a described input
or output model/tokenizer directory. This prevents the report itself from
changing bytes it is meant to identify; it adds no execution or policy gate.
The helper's `--budget-seconds` sets the workflow's elapsed-time budget
(default 86,400 seconds), checked between operations; it does not interrupt an
in-progress file scan or authorize training. Keep the
output outside the source artifact directories. The base coordinator environment
needs no ML dependencies for this completed-result path.

Resources follow one rule with three cases. The generic helper records
`resources: {}`; it does not interpret resource claims embedded in a host
report, and those measurements remain available in the pinned evidence. A host
that writes `actuator.native-run/v1` directly may report explicit resources in
that schema when it can bind them honestly. An in-repo project wrapper that
names its producing format and binds a FIXED named field list verbatim
may also report them: a named list's failure mode is omission of a new upstream
field until it is listed, never invention (a project wrapper lives with its
project). The generic helper still does not: copying numbers out of
arbitrary native reports would turn a byte-identity helper into a second,
implicit report parser.

For native task qualification, add the documented `evaluate` contract to the
generated workflow and supply its actual completed evaluation manifest or
native evaluator command. A host's `passed` flag alone is not an acceptance rule.

## Boundary and rationale

A stage has `id`, `input: original|previous`, `require` and exactly one of `recipe`
or `native`. Global `runtime` and `acceptance` apply to recipe stages, with their
Transformers meaning; native-only workflows use each native evaluator's own contract.

A native declaration contains:

| Field | What it binds | Why |
|---|---|---|
| `host` | Human-readable native runner name | Identify whose training/runtime semantics apply. |
| `run` | Exactly one pinned `result` or `command` | Admit completed research or invoke its existing runner. |
| `config`, `data` | Pinned host inputs | Keep the method and its consumed workload traceable. |
| `evaluate.operation` | Pinned result or evaluator command | Use the native task evaluator and intended runtime. |
| `evaluate.workload` | Pinned rubric, task/data manifest or evaluation config | Make the comparison contract explicit. |
| `evaluate.acceptance` | Metric bounds fixed in the workflow | The evaluated model/result cannot choose its own pass criteria. |

Pins use `{path, sha256}` with the `sha256:` prefix. Commands specify an explicit
`executable`, pinned `entrypoint`, argument list, `cwd` and optional environment
values. Use non-secret settings in YAML; ordinary process environment remains the
host's responsibility. Substitution is by exact argument token, with no implicit
shell expansion:

- Runner: `{input_model}`, `{input_tokenizer}`, `{result}`, optionally `{stage_dir}`.
- Evaluator: `{reference_model}`, `{reference_tokenizer}`, `{candidate_model}`,
  `{candidate_tokenizer}`, `{result}`.

The selected executable may be a different environment from Actuator. A native
shell script can be invoked through its explicit shell interpreter. This is a
local subprocess boundary, not a new remote executor, serving supervisor or DAG
platform. Shell-script subprocess lifetime remains owned by that script/host.

A host run manifest uses `schema: actuator.native-run/v1`, `status`,
`input_model`, `input_tokenizer`, `artifact_kind: deployment|checkpoint`,
`artifact`, `tokenizer`, `evidence`, `resources` and an optional `reason`.
Artifact descriptors bind `{path, format, sha256, files}`. The digest covers the
ordered relative file names and bytes using `inspect_artifact`; it is not a
Hugging Face revision or a hash of a JSON manifest. A manifest cannot identify an
old evaluation merely by a directory path whose bytes may later change.

A native evaluation manifest uses `schema: actuator.native-evaluation/v1`,
`status`, `reference`, `candidate`, `workload`, `evidence`, and `reason`. Each arm
binds its artifact, tokenizer, runtime, hardware, rendering and named numeric
metrics. Completed comparisons require matching runtime/hardware/rendering and
the declared tokenizer/workload. Evidence contains pinned native reports, raw
measurements and relevant lineage. The adapter records the native evaluator's
measurements; the coordinator does not independently reproduce arbitrary judge
scores simply because the files have hashes.

Each metric rule can bound `candidate_minimum`, `candidate_maximum`,
`change_minimum` or `change_maximum`, where change is candidate minus original.
For example, loss preservation uses `change_maximum`; score preservation uses
`change_minimum`. Values are not restricted to fractions, so CE/PPL, judge scores
and measured resource quantities retain their actual units.

Evaluation is optional when recording an existing native run. Without it the
verified run and artifact remain visible, qualification is indeterminate and no
dependent stage starts. A checkpoint likewise does not invoke a deployment
evaluator, even if one is declared. This lets a training checkpoint enter
the stack without fabricating an evaluator or calling it deployable.

- `qualified`: all declared bounds are measured and met with matching evidence.
- `not_qualified`: a measured bound is violated.
- `indeterminate`: a required measurement/comparison is unavailable or the output
  is a resumable checkpoint without a deployment export.
- `failed`: invocation, schema, identity or evidence verification failed.

Only a qualified final deployment artifact produces `qualified.json`.
`qualification.json` records every other outcome and its reason. A rejected model
is a valid, useful product result. Hash verification proves which bytes were
admitted; it is not a signature, an independent scientific reproduction or a
claim about hardware that did not run.

The CLI exits 0 for `qualified`; 4 for a completed workflow whose
qualification is `indeterminate` (admitted; evaluation pending — an
unevaluated intake or resumable checkpoint has not lost or rejected the
training artifact; attach the native evaluator to move it); and 2 for
`not_qualified` or `failed`. `actuator explain <report-dir>` mirrors the same
contract, with one rule that outranks it: any integrity `MISMATCH` exits 2
even when the recorded status looks good. Exit 3 — exactly 3 — is an Actuator
defect, never a verdict. Read the recorded status and reason before
interpreting a nonzero exit as a process crash.

### Recover a failed sequence

`run-workflow` deliberately ships no retry or resume command; the native
launcher retains checkpoint/resume authority. When a workflow fails
mid-sequence after a stage qualified, the recovery is the intake path itself:
admit the completed stage's result via `result:` pins (`actuator
import-native-run`, or a hand-authored completed-run workflow resolved with
`actuator lock`) and rerun the remaining stages as a fresh workflow in a new
report directory. The failed run's rendered output names the last qualified
stage. Completed-result admission IS the resume mechanism; the recovered
sequence keeps the original model as its reference, exactly like any other admission.

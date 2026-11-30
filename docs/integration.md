# Integrating a host or authoring a Pack

This guide describes Actuator's integration surface. Use it to attach Actuator to
a training host or assemble the smallest supported extension package. The
[contract facade](../actuator/contract/__init__.py),
[loader](../actuator/contract/loader.py), and shipped adapters define the
interface.

For running the CLI and reading receipts, use the [user guide](usage.md). The
commands on this page run from the repository root with Actuator's environment active
(`source actuator-env/bin/activate` after the README's install).

## Why the boundary is shaped this way

Actuator owns the controller, not the training loop. The host still owns model
state, optimizer state, data movement, checkpoint files, and the exact instant at
which a write or verb is safe. The Actuator Host Contract (AHC) therefore makes a
host declare what it can observe and change before a controller is built. A
controller can then be rejected at preflight instead of failing after a long run.

The remaining rules follow from that ownership boundary:

- A [`StepBudget`](../actuator/core/budget.py) is the one optimizer-step clock.
  The host supplies world size, accumulation, micro-batch size, and optional
  sequence length so step-, sample-, and token-based schedules do not drift.
- Signals are serializable values with an `as_of_step`; declared reductions and
  staleness limits prevent a controller from treating an old or rank-local value
  as current global truth.
- Controllers stage requests. The session applies bounded knob writes together
  at a host barrier, after slew, bounds, and quantization (and the knob deadband
  for a level writer such as the exciter; a controller law's writes pass it).
  Controllers never mutate trainer objects directly.
- A knob has one writer per phase. Compose cascade or selector stages when
  controllers must cooperate; arbitrary multi-writer arbitration is not shipped.
- Every requested verb is provisional until the host reports that exact verb as
  applied, refused, or expired. A request in an audit log is not proof that a
  checkpoint, evaluation, halt, or rollback happened.
- Controller state is plant state. A restorable run must pair controller state
  with the matching model/optimizer checkpoint, or refuse the restore.

Those rules are the minimum needed to make shadowing, replay, rollback, and the
receipt mean the same thing across hosts.

## Start with the smallest supported path: TRL

If the training loop is a constructed TRL `Trainer`, `SFTTrainer`, or
`DPOTrainer`, use the shipped one-call attachment:

```python
from actuator.adapters.trl import attach, format_receipt

with attach(
    trainer,
    recipe,
    audit_path="runs/my-run/actuator-audit.jsonl",
    run_key="my-run",
) as run:
    result = run.train()
    print(format_receipt(run))
```

`recipe` is the same contract recipe consumed by `actuator.contract.build`; use
the [contract demo](../examples/contract_run.py) and loader rather than copying a
second schema into integration code. `audit_path` should be persistent.

[`attach`](../actuator/adapters/trl/attach.py) installs the callback, builds and
preflights the contract, enables callback-state restoration, and returns an
`AttachedRun` context manager. Liger stays as the trainer was built, and a
`loss.beta` write reaches its fused loss; a recipe that pairs Liger with a frozen
reference taken on stock kernels (the DPO anchor tier) is refused at validation, by name.
Gradient control has a further
boundary: `grad_clip="actuator"` is refused under fp16 or a live GradScaler, where
the gradient norm it reads is loss-scaled; a trainer-owned fixed clip can hide the
raw gradient norm. Loss terms that require a differentiated forward pass use one of
the two shipped trainer integrations, `ActuatorDPOTrainer` (the DPO anchor) and
`ActuatorDistillTrainer` (distillation). A callback cannot add a differentiated term
after loss construction.

The TRL host declares the `T1` transport ([in-process](#the-transport)), a `world_size` equal to the
trainer's process count, and the following capabilities:

- events: run start, loss ready, step, evaluation report, checkpoint saved,
  phase change, and run end;
- verbs: halt at the next step, synchronous save-checkpoint, asynchronous
  request-evaluation, and rollback only when a supervisor is configured;
- no `skip_step`, `skip_batch`, or pause verb;
- controller checkpointing bundled into trainer callback state when a checkpoint
  store is available.

TRL is the one trainer backend.

### Smallest no-download end-to-end example

The existing simulated-host module exercises the AHC without a model download or a
trainer stack. Point its globals at a fresh temporary directory
before calling `main()`:

```bash
python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp

from examples import contract_run

contract_run.OUT_DIR = Path(mkdtemp(prefix="actuator-contract-"))
contract_run.AUDIT_PATH = contract_run.OUT_DIR / "contract_run.jsonl"
raise SystemExit(contract_run.main())
PY
```

It runs one bounded recipe through warm excitation, shadow control, audited
promotion to active, a staged barrier, checkpointing, and rollback. It writes an
append-only log in the printed temporary path and prints a receipt. Running
`examples/contract_run.py` directly instead uses `examples/out/contract_run.jsonl`
and unlinks an existing file at that path before the demo. This demonstrates the
contract on a deterministic plant; it is not evidence for TRL, a real model, GPU,
or distributed execution.

## Integrating another host

Do not start with a new adapter framework. Implement only what the host can
truthfully support, then let `build()` run the existing preflight and session.

### 1. Define the authoritative clock

Create one `StepBudget(total_optimizer_steps, world_size, grad_accum,
micro_batch, seq_len)`. Reconcile the host's optimizer-step counter to it. Emit
one `STEP` only after one optimizer update; micro-batches do not advance this
clock. All phase boundaries, schedule positions, cadences, patience, cooldowns,
receipts, and token estimates derive from that budget.

### 2. Declare capabilities before building

Return a [`HostCapabilities`](../actuator/contract/host.py) containing:

- required events (`RUN_START`, `STEP`, `RUN_END`) and any optional events the
  host really emits;
- each signal, its source mode, reduction, units, cadence, and truthful
  freshness;
- every bounded knob the host can bind to a real plant mutation;
- supported verbs and their actual latency;
- checkpoint mode (`bundled`, `paired`, or `none`), run directory, counters,
  world size, decision rank, and transport (`T1`).

Preflight compares those declarations with every controller's required events,
verbs and their latency, counters, signals, and knobs. A missing capability is a
refusal, not something the adapter should emulate silently.

One thing the `HostAdapter` protocol does not show: it lists capabilities, verb
application, and plant checkpoint methods, but `build()` also calls
`host.declare_knob(spec)`. A new host must implement `declare_knob` as a shipped
host does; satisfying the type protocol alone is not sufficient.
The [`SimulatedPlantHost`](../actuator/contract/simhost.py) and
[`TRLHost`](../actuator/adapters/trl/host.py) are the references.

### 3. Emit a frame at a legal control point

At a mutable event, collect the declared signals into a `SignalFrame` with the
current optimizer step and per-value `as_of_step`. `STEP`, `PRE_STEP`,
`LOSS_READY`, `PHASE_CHANGE`, and `EPOCH_BOUNDARY` are mutable; reporting-only
events cannot produce control decisions. Use the declared rank reduction before
publishing a value.

On the decision rank, call `session.control_point(frame, event=...)`; it runs
decide, wire serialization/broadcast, and `apply_package()` through the one
staged knob barrier. Followers apply the broadcast package with
`session.apply_package()`, not their own controller decision. After each verb has
really crossed the host boundary, call `session.confirm_verb()` with that exact
verb result. Do not infer success from issuance.

### 4. Make recovery atomic

The [checkpoint contract](../actuator/contract/checkpoint.py) supports two
restorable forms:

- **bundled**: embed `{"actuator": session.state_dict()}` in the host's own
  checkpoint;
- **paired**: write `actuator_state.json` and then its digest-bearing
  `actuator_manifest.json` beside the matching plant checkpoint.

Restore validates run identity, step, digest, and required controller state
before changing either side. Rollback first validates both plant and controller
state, then restores them together and forks the audit branch. A host offering
rollback must provide that pairing; saving only controller state is not
rollback support. Forced detached recovery intentionally reinitializes mismatched
controller state and brands later decisions accordingly; it cannot waive state
marked required on load.

### 5. Adopt control deliberately

Modes are operational boundaries, not display labels:

| Mode | Controller runs | Knob writes reach plant | Verbs reach host |
|---|---:|---:|---:|
| `off` | no | no | no |
| `shadow` | yes | no | no |
| `guard` | yes | no | yes |
| `active` | yes | yes | yes |

Shadow records counterfactual writes against real observations. Guard allows
safety verbs while keeping continuous writes counterfactual. Promotion to active
is an audited operator/config action. By default it resets the memory of a
kernel stage (for a PI: its previous error, the P law's bias and the smoothing),
so its first active tick does not step; a Pack stage keeps its law's state
across the promotion. Under the velocity-form PI the knob itself, read
back from the plant, is the integrator, so a shadowed controller carries no
wound-up integral into the promotion. Keeping the memory must be an explicit
choice (`carry_state`). A
promotion into `active` must pass the same eligibility checks as attaching at
`active` (leverage, sensor qualification, Pack refusals): when one fails,
`set_mode` raises `ActuatorRefusal` naming the gate, writes a `mode.refused`
audit note, and leaves the binding on its current rung. A promotion replayed on resume goes through
`set_mode` and is checked the same way.

## The transport

The transport is the in-process callback (`T1`, the contract's one `transport` value):
the host exposes lifecycle hooks and a write barrier, and the session runs beside the
trainer. There is no out-of-process transport: moving controller computation out of
process adds coordination and expiry behaviour without adding plant capabilities. A host
over a socket would see the same serializable `SignalFrame` contract.

## Authoring a ProbePack

A ProbePack is evidence: a frozen, seed-pinned prompt set with a deterministic
rubric and reproducible provenance. Start from the working scaffold:

```bash
actuator init probe-pack my-probe --dest /path/to/packs
```

This creates `/path/to/packs/my-probe` with a pinned Actuator dependency, an
`actuator.packs` entry point, manifest, two placeholder prompts, provenance and
README. The generated placeholder is valid so
the authoring loop starts from a loadable artifact, but it is not publishable
evidence. The scaffold does not construct probes for you and adds no data-quality
sensors: you write the prompts and pick one of the shipped rubrics.

To finish it:

1. Replace `prompts.jsonl` with the intended fixed rows and stable IDs.
2. Select one shipped, model-free rubric: `final_number_exact_match`,
   `format_adherence`, `refusal_markers` or `squad_json_exact_match`. Record the mask
   policy and seed.
3. Fill source, source revision, selection method, extraction script, and row
   indices in `pack.json`/`PROVENANCE.md`.
4. Recompute the SHA-256 over the exact JSONL bytes and update the recorded
   digest. Loading refuses a mismatch.
5. Install the directory in the intended environment and run
   `actuator packs list`. Discovery validates the whole manifest and contains a
   broken or colliding third-party pack as one refusal.

[`read_pack`](../actuator/probes/pack.py) validates and loads the pack without a
model or network; the returned `ProbePack.score()` applies its deterministic
rubric. See the existing [probe tests](../tests/probes/test_packs.py) for the supported
artifact behavior.

## Authoring an executable Control Pack

Use one runtime Pack for a sensor/law/knob/default-loop set:

```bash
actuator init runtime-pack my-control --dest /path/to/packs
```

The implementation class is named `Pack`; there is no second `ControlPack`
runtime. “Control Pack” here distinguishes this executable declaration from a
`ProbePack`. The generated module exports a manifest and a `PACK`. Edit the existing
[`runtime` declarations](../actuator/packs/runtime.py):

- a `ContextSensor` or lowerable sensor declares observations and produces a
  serializable measurement;
- a pure controller law implements
  `decide(measurement, setpoint, state) -> (ControlAction, new_state)`;
- `BoundedKnob` or `VectorKnob` declares targets, bounds, slew, and optional
  quantization;
- `LoopSpec` connects sensor, controller, actuator, setpoint, phases, cadence,
  mode, and escalation policy.

The Pack declares requests; it does not call a trainer, mutate a parameter, or
apply a verb. `Pack.verify()` checks JSON-serializability, deterministic repeated
decisions, mutation, target widths, and declared verbs. The manifest's runtime
pointer and its advertised sensor/law/knob/recipe names must exactly match the
runtime object or discovery refuses the entire pack.

After installation and `actuator packs list`, select it in a contract recipe:

```yaml
packs:
  loop:
    name: my-control
    mode: shadow
```

[`expand_runtime_packs`](../actuator/contract/loader.py) lowers the declaration to
ordinary AHC signals, scalar knobs, controllers, and bindings. From that point it
uses the same registry, graph, preflight, staged barrier, audit, and checkpoint
path as handwritten contract recipe entries. Vector actuators require explicit
scalar channels. Active reference-gain loops require plant-identification
evidence; changing a Pack name does not bypass that gate.

### What the consuming host must supply

Successful discovery proves the Pack is internally valid, not that a host can
run it. Before selecting active mode, verify that the consumer:

- produces every requested signal with the declared reduction and freshness;
- binds every lowered scalar knob name to the intended real actuator;
- emits the required events and authoritative counters;
- implements every requested verb at no worse than the declared latency;
- persists audit/run state and pairs controller and plant checkpoints; and
- supplies required qualification, leverage, and plant-identification evidence.

If any item is missing, keep the Pack unselected or in shadow only when
preflight permits it. Do not add aliases or pretend capabilities inside the Pack
to compensate for a host seam that does not exist.

## Built-in Packs and host support

The four built-ins in [`builtin.py`](../actuator/packs/builtin.py) work at the
contract and library level. Stock TRL cannot use any of them end to end:

| Pack | Contract it declares | Why stock TRL cannot use it end to end |
|---|---|---|
| `spike-guard` | `stability/grad_zscore`, abstract `grad_clip`, `skip_step` and halt | TRL binds `optim.max_grad_norm`, not `grad_clip`, and does not declare `skip_step`. |
| `constrained-opt` | constraint signals and `loss_weight` feedback | TRL does not produce/bind those abstract channels; active feedback also needs plant-ID evidence. |
| `safe-rl` | episode-cost signal and `loss_weight` | The stock TRL adapter supplies neither channel. |
| `multi-loss-balance` | vector task losses and task-weight channels | The stock TRL adapter does not expose the required vector measurement and scalar actuator bindings. |

The TRL appliance preset named `spike_zscore` is a separate concrete recipe
around TRL's `optim.max_grad_norm`/halt path. It is not the generic
`spike-guard` Pack, and its own ownership and qualification checks can still
refuse compilation. Do not use that preset as evidence that the Pack's abstract
`grad_clip + skip_step` contract is supported.

## Limits

- The `HostAdapter` annotation does not include `declare_knob`, which the loader
  requires, so a custom host must follow the reference hosts.
- There is no out-of-process transport and no hosted trainer backend.
- Stock TRL cannot use the four built-in runtime Packs end to end.
- The ProbePack scaffold does not construct probes from a data pipeline.

## Where the code is

- [contract session and barrier](../actuator/contract/host.py),
  [events](../actuator/contract/events.py), [signals](../actuator/contract/signals.py),
  [knobs](../actuator/contract/knobs.py), and
  [checkpointing](../actuator/contract/checkpoint.py);
- [TRL attachment](../actuator/adapters/trl/attach.py),
  [host capabilities](../actuator/adapters/trl/host.py), and
  [callback seam](../actuator/adapters/trl/callback.py);
- [Pack manifest](../actuator/packs/manifest.py),
  [discovery](../actuator/packs/discovery.py),
  [scaffold](../actuator/packs/scaffold.py), and
  [runtime lowering tests](../tests/contract/test_runtime_pack_lowering.py);
  [runtime Pack tests](../tests/packs/test_runtime.py).

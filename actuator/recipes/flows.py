"""The appliance flow, one stage per clause.

    Flow: **baseline** (probe + slow-loop eval of the untouched model) ->
    **calibrate** (WARM + SETPOINT_CAL: measure achievable PV range, resolve
    setpoints, PRBS window, plant-ID gate) -> **steer** (controlled run) ->
    **guard** (guardrails + rollbacks) -> **export** (backend-native +
    compressed-tensors/GGUF/MLX as applicable) -> **receipt**.

All six ship. Every transform uses the backend model's native save surface. GGUF
and MLX are real, fail-closed
adapter calls in :mod:`actuator.actuators.export`; they require an explicit
installed converter because selecting a deployment type or re-quantization
policy after training is not an appliance default. Every path runs the ship-gate
first, and a blocked gate writes no artifact at all because an export is blocked
rather than labelled.

**steer and guard are one stage, not two.** They are one `trainer.train()` under
one contract: the guardrails are bindings in the same assembly the controllers are
in, and the ladder decides once per control point. Splitting them in the code
would be two derivations of one run.

**Torch is imported inside functions.** ``actuator validate`` and ``actuator
explain`` must reach a verdict with no trainer stack, and a module-level import
here would pull one into every invocation of every command.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from actuator.audit.evidence import EvidenceBundle, bundle_for
from actuator.audit.receipt import (
    build_receipt,
    heldout_outcome,
    outcome_for,
    render_receipt,
    write_receipt,
)
from actuator.audit.shipgate import ship_gate
from actuator.data.rows import SUFFIXES, split_parts
from actuator.errors import (
    ActuatorDefect,
    ActuatorRefusal,
    plain_error,
    refusal_record,
    write_refusal,
)
from actuator.eval import heldout as heldout_check
from actuator.eval.heldout import HeldoutScore
from actuator.eval.spec import HELDOUT, LM_EVAL, REFUSALS, is_pack, lm_eval_task
from actuator.probes import ProbePack, load_pack
from actuator.probes.pack import PackScore
from actuator.recipes.compile import (
    CompiledRecipe,
    CompileError,
    compile_recipe,
    deep_copy_config,
)
from actuator.recipes.schema import ApplianceRecipe, hub_source, load_recipe

logger = logging.getLogger(__name__)

__all__ = [
    "ADAPTER_DIR",
    "ORIGINAL_SOURCES_ENV",
    "PHASES",
    "PHASES_FILE",
    "QUALIFICATION_ALIGNMENT",
    "QUALIFICATION_SAMPLES_FILE",
    "REFUSED_FILE",
    "RUN_ARTIFACTS",
    "TRAINED_FILE",
    "TRAINING_STAGE_ENV",
    "ChildFailed",
    "FlowError",
    "Reference",
    "StageRecord",
    "after_training",
    "baseline",
    "calibrate",
    "claim_run_dir",
    "controller_block",
    "download",
    "export_stage",
    "local_dataset_path",
    "looks_like_local_dataset_path",
    "measure_reference",
    "reference_cache_dir",
    "reference_was_cached",
    "refuse_before_spending",
    "refuse_sampling_request",
    "refuse_unavailable_engine",
    "refuse_unidentified_gains",
    "run_measurement",
    "run_recipe",
    "steer_and_guard",
    "validate_document",
    "write_qualification_samples",
]

QUALIFICATION_SAMPLES_FILE = "qualification-samples.json"
"""The producer artifact of a qualification-sampling run.

Written into the run directory by :func:`steer_and_guard` when sampling is
requested: the paired (fast PV, slow ground truth) series per sensing wire, the
sampling cadence, and the plant identity they were measured on. It is the input
of the innovations gate — ``qualification.samples`` may name this file's
path, and :func:`actuator.contract.qualify.validate_declared_qualification`
reads it verbatim. The artifact is samples, never a verdict: the gate is always
recomputed by whoever consumes it. Beside the samples, each loop's ``model_tolerance``
(:func:`_model_tolerances`), the bound an active loop's identified gains are certified against,
so a controlled run that pins this file takes it without the user computing it
(:func:`_qualification_tolerance`)."""

TOLERANCE_RULE = (
    "3 x the sample standard deviation of the first differences of the loop sensor's per-step "
    "readings over this qualification run"
)
"""How a qualification run sets each loop's ``model_tolerance`` (:func:`_model_tolerances`): the
control-chart convention for a bound set by measured noise, three standard deviations of the
readings' step-to-step changes."""

QUALIFICATION_ALIGNMENT = (
    "each row's fast PV and slow ground truth measure the SAME parameters: the "
    "model as it entered optimizer step `step`, before that step's update was "
    "applied. The ground truth is scored at on_step_begin and the fast PV is "
    "read at on_step_end from the value the step's own forward pass produced "
    "(compute_loss for cached sensors, on_pre_optimizer_step for gradient-domain "
    "ones)."
)
"""The pairing convention written into the artifact.

**What it prevents.** Sampling both halves at ``on_step_end`` would pair the fast
PV, the reading the step's forward pass produced (pre-update, the contract's own
sensor convention), with a probe generated from ``trainer.model`` — which
``optimizer.step()`` has already updated. Every row would pair ``PV(theta_k)``
with ``truth(theta_k+1)``: the series would be offset by one update, so a sensor
that genuinely tracks its ground truth would be measured at lag 1 and its
correlation attenuated toward the gate's refusal threshold. The gate's whole
question is whether two series move together step to step, and the answer would
be computed on a shifted pairing.

**Why the convention is the pre-update parameters** rather than the post-update
ones: every fast PV in the product is already measured there — a cached
``compute_loss`` reading (``anchor_drift_signal``) or a gradient-domain sensor
read at ``on_pre_optimizer_step`` — and the control frame built at
``on_step_end`` carries those readings forward under exactly this convention.
Measuring the slow ground truth on the PV's side of the update therefore makes
the artifact agree with the rest of the stack; moving the PV instead would
require re-deriving it after the update, which no host offers.

**Why it is recorded in the artifact** and not only in the code: a correlation
is a claim about a pairing, and a consumer reading ``sensor`` and ``target``
cannot otherwise tell which parameters each column describes. It also makes a
future change to the convention visible in the evidence rather than silent."""

PROBE_SCORES_FILE = "probe-scores.jsonl"
"""The run's probe scores at the recipe's ``probe_scores`` cadence,
one row per pack per scoring, appended as each scoring finishes; the search driver
reads complete lines while the run trains. Not evidence on the receipt, which is
unchanged by it."""

PROGRESS_FILE = "metrics.jsonl"
"""Live training progress, one JSON object per log event, written by
``actuator.adapters.trl.progress.ProgressCallback`` on a TRL run and by the mlx engine."""

PHASES_FILE = "phases.jsonl"
"""The run's phases as they happen, for a page that names them (a terminal reads the account's
lines): one JSON object per line, ``{"phase", "state", "at", "bytes_done", "bytes_total"}``,
``phase`` one of :data:`PHASES`, ``state`` ``started`` or ``done``, ``at`` the time in UTC
(ISO 8601), the two byte counts ``null`` outside a download. Written by the process that runs
each phase, at the boundaries of the stages the receipt records (:class:`StageRecord`); a phase
whose stages run in two processes (a LoRA run's adapter, then its merge) is started and done in
each. A phase started and never done is where the run stopped. Started afresh for each run, as
:func:`measure_reference` begins, and not in :data:`RUN_ARTIFACTS`: progress, not the run's
record, so a run refused before it trained leaves no row that marks its folder as taken."""

PHASES = ("download", "measure_original", "train", "measure_trained", "save", "export")
"""The phases :data:`PHASES_FILE` names: the model's download, the original model's measurement,
the training (calibration with it), the trained model's measurement, writing the trained model
(the scored export or the adapter, its merge and a ``transform.merge_back`` blend) and the
gate's export."""

FINAL_MEASUREMENTS = "final-measurements.json"
"""The trained model's held-out and lm-eval measurements, beside ``final-completions.json``
(the packs'), as the measurement process returned them."""

REFUSED_FILE = "refused.txt"
"""The training stage's refusal (:data:`TRAINING_STAGE_ENV`, one process or many), or under a
multi-process launch the writer rank's, one plain sentence, written into the run directory the
launcher reads (the stage's variable, else ``--out``, then ``--new-run-id``) for a refusal at
any point of :func:`run_recipe`, before its own ``claim_run_dir`` included: a failing process's
exit reaches the launcher only as an exit code (torch elastic's failure, under a launch), so the
launcher prints this sentence and exits 2. Not in :data:`RUN_ARTIFACTS`: a refusal is no run's
record, and the next run into the directory must not be refused for it."""

TRAINING_STAGE_ENV = "ACTUATOR_TRAINING_STAGE"
"""Set, to the run directory, in the environment of the process the launching process starts to
train (``cli/launch.py`` sets it, and accelerate's ranks inherit it). There
:func:`run_recipe` runs the training stage only: calibration, training, the scored export
(:data:`SCORED_EXPORT`; for a LoRA run under FSDP2 or on a 4-bit base, the adapter alone, merged
by :func:`after_training`) and :data:`TRAINED_FILE`, then ``EXIT_OK``; its refusals go to
:data:`REFUSED_FILE` in that directory. The launching process then measures, gates, exports and
records the run (:func:`after_training`) once this process has exited: a trainer's libraries
keep references to the model that no public call releases (Unsloth 2026.10.8's generated
trainer keeps one), so a training
process gives the GPUs back by exiting, as the reference tools' training commands do (Axolotl's
train, merge-lora and evaluate are separate commands; TRL's ``sft.py`` trains, saves and exits).
An environment variable, not a command-line flag: the stage runs the same ``run`` command line."""

ORIGINAL_SOURCES_ENV = "ACTUATOR_ORIGINAL_SOURCES"
"""The preparation-produced model/tokenizer/template source record, as JSON, inherited by the
training stage. It binds the independently loaded child recipe to the exact Hub revision and
content identity the parent measured without making any runtime field part of the user's recipe
document or making every rank hash the model again."""

TRAINED_FILE = "trained.json"
"""The training stage's record for :func:`after_training`, written by the writer rank into the run
directory after the scored export: what the stages after training read of the training. Its
keys, as JSON:

- ``contract_receipt``: ``dict | None``, the controlled run's contract receipt
  (``run.receipt()``); ``None`` with control omitted;
- ``audit_path``: ``str | None``, the run's audit log; ``None`` with control omitted;
- ``training``: ``dict``, what the trainer ran with, read back as it finished (the receipt's
  ``training`` block);
- ``staged``: ``dict | None``, the scored export's record (``ExportArtifact.as_dict()``:
  ``format``, ``path``, ``digest``, ``files`` as a list, ``exporter``, ``metadata``); ``None``
  when the stage wrote the adapter alone, for :func:`after_training` to merge (``merge``);
- ``merge``: ``dict | None``, present (not ``None``) exactly when ``staged`` is ``None``: what
  the merge reads off the trained model (``methods.trained_config``: ``bos_token_id``,
  ``eos_token_id``, ``pad_token_id`` and ``generation_config``, ``generation_config.json``'s
  text as JSON, or ``None`` for a model that does not generate);
- ``stages``: ``list[dict]``, the stage records this stage made (``StageRecord.as_dict()``:
  ``name``, ``status``, ``seconds``, ``detail``), calibration's and training's;
- ``calibration``: ``dict``, the calibration record as the receipt carries it (after the
  stand-down of the controllers it left unresolved);
- ``compile``: ``dict``, what calibration compiled the recipe with, so the launching process
  compiles the same recipe (:func:`compile_recipe` is a function of the document and these):
  ``setpoints`` (``dict[str, float]``, each probe's measured PV reference) and
  ``identified_gains`` (``dict[str, dict[str, float]]``, each controller's ``k_p`` and ``k_i``).

In :data:`RUN_ARTIFACTS`: it is this run's record."""

SCORED_EXPORT = "export-native.scoring"
"""The trained model's backend-native bytes, written by :func:`steer_and_guard` for the
final measurement (or, for a LoRA run under FSDP2 or on a 4-bit base, by the merge's process
:func:`after_training` starts, ``methods.merged_export``) and scored from there in a process of
its own, after the training stage's process has exited (:func:`after_training`);
:func:`export_stage` renames them to ``export-native`` when the gate passes and keeps them here,
under this name, when it blocks, so ``actuator export --export-anyway`` can still export them.
Never the deployable artifact, hence the name."""

ADAPTER_DIR = "adapter"
"""A LoRA run's trained adapter as PEFT's ``save_pretrained`` writes it, with the run's tokenizer,
saved by :func:`steer_and_guard` before the adapter is merged into the weights the gate scores:
``actuator export --adapter`` copies it. Kept whatever the gate decides."""

DECODE_LENGTH = 24
"""Mirror of the backends' probe-decoding length
(``actuator.adapters.trl.appliance.MAX_NEW_TOKENS``), for the reference cache key.

Stated here rather than imported because reading it would mean importing a
backend, and this module must stay loadable with no trainer stack. The two are kept
in step by hand: a backend that changed its decoding length without changing this
would have the cache serve an entry generated another way."""


class FlowError(ActuatorRefusal, RuntimeError):
    """A stage could not run, with the recipe key or artifact responsible."""


RUN_ARTIFACTS: tuple[str, ...] = (
    "audit.jsonl",
    "audit.jsonl.runstate.json",
    "warm.jsonl",
    "warm.jsonl.runstate.json",
    "calibration",
    "receipt.json",
    "receipt.json.sha256",
    "contract-receipt.txt",
    "final-completions.json",
    FINAL_MEASUREMENTS,
    # Appended to from the first logged step: a crashed run's rows would gain a second run's.
    PROGRESS_FILE,
    # The trained model's backend-native export, and the bytes written for its final
    # measurement before the gate decides.
    "export-native",
    SCORED_EXPORT,
    # A LoRA run's adapter, before it was merged.
    ADAPTER_DIR,
    # The training stage's record, read by the stages after training.
    TRAINED_FILE,
    # A per-run launch ledger. Nothing in this package writes one; a directory that
    # holds a file of this name is treated as a prior run's record and refused, like
    # the rest of this list.
    "launches.jsonl",
    # The qualification-sampling artifact: paired sensor/ground-truth series
    # measured on THIS run's plant. Evidence about one run, like the audit log.
    QUALIFICATION_SAMPLES_FILE,
    # Appended to while the run trains: a second run would add its rows to these.
    PROBE_SCORES_FILE,
)
"""Everything one run writes that belongs to *that* run.

Deliberately not including ``reference-<key>.json``: a reference is a measurement
of the **untouched** model, content-addressed over model/seed/decode length/pack
digests, so two runs of the same recipe share one by construction and re-measuring
it would produce the same bytes. It is a cache, and the rest of this list is a
record."""


def claim_run_dir(run_dir: Path, *, new_run_id: str | None) -> Path:
    """Take a report directory for this run, or refuse to overwrite a prior one.

    The event log (JSONL) is **append-only**, and audit history is a tree,
    **never rewritten**. Clearing the directory would break both: a second
    ``actuator run`` into the same ``report:`` directory would destroy the first
    run's log with no prompt, no backup and no warning, while the reference cache
    is reused across the two, so they would not even be independent measurements
    of the same model.

    A run directory is therefore claimed, not cleared. ``--new-run-id`` is the
    supported way to run again: it makes a subdirectory, which is a *branch* of
    the report tree rather than a rewrite of it, and the shared reference cache
    stays where both runs can find it (:func:`reference_cache_dir`).
    """
    if new_run_id is not None:
        if new_run_id in ("", ".", "..") or "/" in new_run_id or "\\" in new_run_id:
            raise FlowError(
                f"--new-run-id {new_run_id!r} is not a single directory name. It "
                f"names a subdirectory of the report directory, so a path separator "
                f"or a parent reference would put this run's record somewhere the "
                f"receipt does not point at."
            )
        run_dir = run_dir / new_run_id
    existing = [name for name in RUN_ARTIFACTS if (run_dir / name).exists()]
    if existing:
        raise FlowError(
            f"{run_dir} already holds a completed run's record ({', '.join(existing)}) "
            f"and this run would overwrite it. The event log is append-only and "
            f"audit history is never rewritten, so the "
            f"prior record is left exactly as it is and nothing was run. Use "
            f"--new-run-id <name> to branch this run into a subdirectory, --out "
            f"<dir> to write somewhere else, or move the previous record aside."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    _CLAIMED[:] = [run_dir]
    return run_dir


_CLAIMED: list[Path] = []
"""The run directory :func:`claim_run_dir` last claimed in this process, where
:func:`measure_reference`, which is given the report root (``--new-run-id`` branches below it),
starts the run's :data:`PHASES_FILE`; read once, as :data:`_PREPARED` is kept for
:func:`after_training`."""


def _phase(
    run_dir: Path | None, phase: str, state: str, counts: tuple[int, int] | None = None
) -> None:
    """One row of :data:`PHASES_FILE` in ``run_dir`` (nothing for ``None``: a rank that is not
    the writer), line-buffered as the metrics' rows are, so whole rows land. ``counts``: the
    download's ``(bytes_done, bytes_total)``."""
    if run_dir is None:
        return
    done, total = counts or (None, None)
    row = {
        "phase": phase,
        "state": state,
        "at": datetime.now(timezone.utc).isoformat(),
        "bytes_done": done,
        "bytes_total": total,
    }
    with (run_dir / PHASES_FILE).open("a", buffering=1, encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def reference_cache_dir(run_dir: Path, report_root: Path) -> Path:
    """Where the untouched model's measurement lives — the report **root**.

    Keeping it out of the per-run subdirectory is what makes ``--new-run-id``
    cheap: the reference is the same measurement by its own cache key, so a
    branch run reuses it instead of regenerating identical bytes. It is also
    what keeps it out of :data:`RUN_ARTIFACTS`, since a shared cache is not a
    record of any one run. This is the copy the run uses and its receipt names; the same bytes
    are also kept on this computer for runs that report elsewhere (:func:`baseline`).
    """
    return report_root


def validate_document(
    recipe: ApplianceRecipe, *, processes: int | None = None
) -> tuple[CompiledRecipe, Any]:
    """THE validation sequence, as one composition.

    ``actuator validate`` needs *"would this document run"*: six steps —
    parse-already-done, ``local_dataset_path``, compile, ``refuse_before_spending``,
    per-pack digest re-derivation, contract preflight — composed once here rather than
    by hand in each caller. A hand-written composition of one fact can miss a step
    entirely (``preflight_only``), and another step added to one copy would silently
    not protect the others.

    Returns ``(compiled, preflight_report)``; the caller owns interpreting the
    report (``actuator validate`` renders its findings, a search refuses on them). Raises
    whatever each step raises — every one is an :class:`ActuatorRefusal`.
    ``processes`` is :func:`refuse_before_spending`'s.
    """
    from actuator.contract import PreflightReport, preflight_only

    if recipe.transform.dataset is not None:  # a local file that is not there: refused as
        local_dataset_path(recipe.transform.dataset)  # missing, before a check reads its kind
    compiled = compile_recipe(recipe)
    refuse_before_spending(compiled, processes=processes)
    # The packs' committed bytes, the same check `run` performs at load: a pack
    # whose prompts.jsonl no longer matches its manifest must not pass here and
    # fail after a model load. (heldout and lm-eval:<task> are not packs.)
    for name in dict.fromkeys(compiled.probes):
        if is_pack(name):
            load_pack(name)
    # With control omitted there is no control system to assemble or match against
    # a host (the contract refuses an assembly with no controllers), so the
    # preflight has nothing to find and passes, as `run` does.
    report = (
        PreflightReport() if compiled.control_omitted else preflight_only(compiled.config)
    )
    return compiled, report


def refuse_before_spending(compiled: CompiledRecipe, *, processes: int | None = None) -> None:
    """Every refusal knowable from the document alone, in **one** place.

    ``run_recipe`` and ``actuator validate`` (:func:`validate_document`) both call
    it, so a refusal the document already contains is never put off until the
    recipe runs: ``backends.py`` exists so that nothing passes validate and then
    fails for a reason the document already contained. Two callers, one function,
    no third list to keep in agreement.

    **Plant binding for declared qualifications is enforced here**, because it is
    knowable from the document alone: the document names
    the model it steers, and the samples name the model they were measured on.
    The contract preflight re-runs the same gate at attach for every host, but it
    cannot name the current plant; this is the seam that can, so a mismatch — or
    samples with no plant identity at all — refuses before a byte of compute.

    ``processes`` is how many processes will train: the launching parent of ``--gpus N``
    passes ``N`` before ``accelerate launch``; by default the launch's ``WORLD_SIZE``, else 1.
    GRPO's group rule counts them (``methods.group_size_problem``), so a recipe valid
    on ``N`` GPUs is never refused for counting one process.
    """
    recipe = compiled.recipe
    # Each model the run loads (bind_original_sources' roles), read by the one rule, which
    # refuses a name outside its name@revision syntax.
    for name in (recipe.model, recipe.tokenizer, recipe.trainer_settings.chat_template,
                 recipe.transform.teacher_model):  # fmt: skip
        if name is not None:
            hub_source(name)
    refuse_unidentified_gains(compiled)
    _refuse_unmeasurable_checks(compiled)
    _refuse_unrunnable_document(compiled.recipe, processes)
    transform = compiled.recipe.transform
    if transform.dataset is not None:
        # Both callers refused a path-shaped dataset not on disk before compile (never a
        # Hub lookup in the trainer); here the one on disk is read.
        path = local_dataset_path(transform.dataset)
        if path is not None and path.is_file():
            _refuse_mismatched_rows(path, transform.dataset, transform.kind)
            # GRPO's reward, and on-policy distillation's, which the gate alone reads.
            if transform.reward is not None:
                _refuse_ungradable_rows(path, str(transform.reward))
    from actuator.contract.qualify import validate_declared_qualification

    for wire in sorted(dict(compiled.config.get("signals", {}))):
        cfg = compiled.config["signals"][wire]
        if not cfg.get("qualified"):
            continue
        # QualificationError is an ActuatorRefusal; it propagates as the refusal.
        validate_declared_qualification(wire, cfg, expected_plant=compiled.recipe.model)
    _refuse_untolerated_loops(compiled)


def _refuse_untolerated_loops(compiled: CompiledRecipe) -> None:
    """An ``active`` loop that identifies its gains (none declared) needs a ``model_tolerance``,
    the bound its identified gains are certified against: the tuner's replay check runs only with
    one (``core/graph.py:1083``), and without it gains would be promoted on the gate's other tests
    alone (:func:`_authorized_identification`). It is declared on the controller, or taken from
    the qualification file of the entry the loop regulates, where a qualification run wrote it
    (:func:`_qualification_tolerance`). Refused before anything is spent where neither holds,
    naming both, the second in the manual's order: the qualification run with the loop at
    ``guard`` or ``shadow`` (an ``active`` one meets this refusal), then ``active`` with the file
    pinned; never for ``shadow`` or ``guard``, nor beside declared gains."""
    for cid, spec in compiled.recipe.controllers.items():
        if (
            spec.mode != "active"
            or spec.gains is not None
            or spec.model_tolerance is not None
            or cid not in compiled.ungained
        ):
            continue
        value, why = _qualification_tolerance(compiled, cid)
        if value is None:
            raise FlowError(
                f"controllers.{cid} runs active with gains it identifies, which are certified "
                f"against a model tolerance, and none is set: it declares no model_tolerance, "
                f"and {why}. Declare controllers.{cid}.model_tolerance; or set the loop to "
                f"mode: guard (or shadow), run the recipe once with `actuator run --qualify-every "
                f"N`, which writes each loop's tolerance into its {QUALIFICATION_SAMPLES_FILE}, "
                f"pin that file on the preserve entry whose sensor the loop reads (qualification: "
                f"{{path: ..., sha256: ...}}), and set the loop back to mode: active. Nothing was "
                f"run.",
                facts={"controller": cid},
            )


def _qualification_tolerance(compiled: CompiledRecipe, cid: str) -> tuple[float | None, str]:
    """``(tolerance, "")``: the ``model_tolerance`` a qualification run wrote for controller
    ``cid`` (:func:`write_qualification_samples`) into the qualification file of the entry the
    loop regulates; else ``(None, why)``: that entry names no qualification file, or the file
    holds none for ``cid``. The file is found as the gate finds it: the loop's measurement
    signal, then that signal's ``qualification.samples``, a path or a pin ``{path, sha256}``
    (``contract.qualify._declared_reference``, the gate's own reading of the two forms, both of
    which the gate takes). A pinned file's tolerance is read from the one read whose bytes are
    checked against the pin, as the gate reads its samples (``qualify._samples_from_reference``);
    a file the gate cannot read or verify is the gate's to refuse, which it does first
    (:func:`refuse_before_spending`)."""
    from actuator.audit.evidence import digest_bytes
    from actuator.contract.qualify import _declared_reference

    measurement = str((controller_block(compiled.config, cid) or {}).get("measurement", ""))
    wire = measurement.removeprefix("signal:")
    signal = dict(compiled.config.get("signals", {})).get(wire) or {}
    evidence = signal.get("qualification") if signal.get("qualified") else None
    reference = (
        _declared_reference(wire, evidence.get("samples"))
        if measurement.startswith("signal:") and isinstance(evidence, Mapping)
        else None
    )
    if reference is None:
        return None, (
            f"the preserve entry whose sensor it reads ({wire or measurement}) declares no "
            f"qualification"
        )
    path, pin = reference
    try:
        payload = Path(path).expanduser().read_bytes()
        document = json.loads(payload)
    except (OSError, ValueError):
        return None, f"its qualification file {path} could not be read"
    if pin is not None and digest_bytes(payload) != pin:
        return None, f"its qualification file {path} is not the bytes its pin names"
    tolerances = document.get("model_tolerance") if isinstance(document, Mapping) else None
    entry = tolerances.get(cid) if isinstance(tolerances, Mapping) else None
    value = entry.get("value") if isinstance(entry, Mapping) else None
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not (math.isfinite(value) and value > 0)
    ):
        return None, f"its qualification file {path} holds no model_tolerance for {cid}"
    return float(value), ""


def _refuse_unmeasurable_checks(compiled: CompiledRecipe) -> None:
    """A ``heldout`` or ``lm-eval:<task>`` check the run could not take, refused before the
    untouched model is measured: no held-out rows to judge on; an lm-eval task lm-eval cannot
    judge it with (not installed, a group or a tag, no such task, a task that runs the code
    the model writes: ``harness.task_problem``, from lm-eval's task index); a
    sensor on either (a sensor reads a probe pack's prompts while the run trains; these are
    measured at the run's two ends); ``heldout`` under anything but ``no-regression`` (its
    per-row scores have no fraction a tolerance could be taken of); or, for a reward model,
    any check but ``heldout``: a reward model scores answers and writes none, so it is judged
    by how often it scores the chosen answer above the rejected one."""
    recipe = compiled.recipe
    if recipe.transform.kind == "reward":
        others = sorted({probe for probe in compiled.probes if probe != HELDOUT})
        if others:
            raise FlowError(
                f"preserve: a reward model scores answers and writes none, so {others} cannot "
                f"judge it; it is judged on your held-out pairs (heldout: how often it scores "
                f"the chosen answer above the rejected one). Judge it with heldout alone. "
                f"Nothing was run."
            )
    for entry in recipe.preserve:
        if is_pack(entry.probe):
            continue
        if entry.sensor is not None:
            raise FlowError(
                f"preserve: {entry.probe} is measured at the two ends of the run, and a "
                f"sensor ({entry.sensor}) reads a probe pack while the run trains. Drop the "
                f"sensor from this entry, or steer on a probe pack. Nothing was run."
            )
        if entry.probe == HELDOUT and not entry.setpoint.is_invariant:
            raise FlowError(
                f"preserve: heldout is checked as no-regression only (the export is blocked "
                f"when the trained model is significantly worse on your held-out rows); "
                f"{entry.setpoint.text!r} asks for a tolerance its per-row scores cannot "
                f"take. Declare setpoint: no-regression for it. Nothing was run."
            )
    mid_run = recipe.probe_scores.items if recipe.probe_scores is not None else None
    named = [probe for probe in mid_run or () if not is_pack(probe)]
    if named:
        raise FlowError(
            f"probe_scores.items: {named} are measured at the two ends of the run; "
            f"probe_scores scores probe packs while it trains. Name packs there, or drop "
            f"the entry. Nothing was run."
        )
    if recipe.probe_scores is not None and not any(is_pack(e.probe) for e in recipe.preserve):
        raise FlowError(
            "probe_scores scores the probe packs of preserve while the run trains, and preserve "
            "has none. Add a pack to preserve (format-invariants, for example), or drop "
            "probe_scores. Nothing was run."
        )
    probes = set(compiled.probes)
    if HELDOUT in probes and heldout_check.unseen(recipe.transform.dataset) is None:
        raise FlowError(heldout_check.no_split(recipe.transform.dataset))
    tasks = sorted(task for task in map(lm_eval_task, probes) if task is not None)
    if tasks:
        from actuator.eval.harness import task_problem

        for task in tasks:
            problem = task_problem(task)
            if problem is not None:
                raise FlowError(f"{problem} Nothing was run.")


def _refuse_unrunnable_document(recipe: ApplianceRecipe, processes: int | None) -> None:
    """What the document makes knowable that would otherwise be refused only after the
    untouched model is measured: GRPO's group rule on the number of processes that will
    train (``methods.group_size_problem``; asked through the adapter, where TRL is
    installed, since nothing else trains GRPO); ``training.select_best`` without the
    development part the data step holds out; and the mlx engine's, which
    trains on a data-step split: a dataset that is not one. What the schema
    refuses beside the mlx engine (``probe_scores`` among them,
    ``ApplianceRecipe._engine_is_meaningful``) is refused at parse; its machine check is
    :func:`refuse_unavailable_engine`'s, at run time."""
    import importlib.util

    if (
        recipe.transform.kind == "grpo"
        and importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("trl") is not None
    ):
        from actuator.adapters.trl.methods import group_size_problem

        count = processes if processes is not None else int(os.environ.get("WORLD_SIZE", "1"))
        problem = group_size_problem(recipe, count)
        if problem is not None:
            raise FlowError(problem)
    if recipe.trainer_settings.resume_from_checkpoint is not None:
        refuse_unresumable(recipe.trainer_settings.resume_from_checkpoint)
    dataset = recipe.transform.dataset
    parts = split_parts(dataset) if dataset is not None else None
    if recipe.trainer_settings.select_best and (parts is None or "dev" not in parts):
        raise FlowError(
            f"training.select_best keeps the checkpoint that does best on the development "
            f"rows the data step holds out, and transform.dataset ({dataset}) has none beside "
            f"it. Split the data first (actuator data split, or actuator train), or switch "
            f"select_best off. Nothing was run."
        )
    if _engine(recipe) == "mlx" and parts is None:
        raise FlowError(
            f"The Mac engine (training.engine: mlx) trains on the parts the data step splits a "
            f"file into, and transform.dataset ({dataset}) is not one. Train with `actuator "
            f"train --data FILE`, which splits it, or point transform.dataset at the "
            f"train.jsonl that `actuator data split` writes. Nothing was run."
        )


def whole_checkpoint(checkpoint: Path) -> bool:
    """Whether the trainer finished writing ``checkpoint``: its ``trainer_state.json`` is there and
    reads, as every resume reads it (``TrainerState.load_from_json``, ``trainer.py:1438``).
    transformers writes that file after everything else a resume reads
    (``Trainer._save_checkpoint``, ``trainer.py:3079-3133``, 5.15.1), so a run stopped while it
    writes a checkpoint leaves it absent, or cut short."""
    try:
        json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return True


def refuse_unresumable(checkpoint: str) -> None:
    """A ``training.resume_from_checkpoint`` the trainer cannot resume (:func:`whole_checkpoint`),
    read as the trainer reads it: as typed, from the directory actuator runs in."""
    path = Path(checkpoint)
    if not whole_checkpoint(path):
        why = (
            "does not exist"
            if not path.exists()
            else "is not a checkpoint written in full (it holds no whole trainer_state.json, "
            "which the trainer writes last)"
        )
        raise FlowError(
            f"training.resume_from_checkpoint: {path.absolute()} {why}; name a checkpoint-<step> "
            f"folder that was written in full, or remove the key to train from the start. Nothing "
            f"was run."
        )


_SFT_ROW_KINDS = frozenset({"sft", "distill"})
"""Transforms trained through TRL's SFT data path, which reads text or
prompt/completion rows (the appliance's `_sft`, `_distill`)."""

_PAIR_KINDS = frozenset({"dpo", "orpo", "reward"})
"""Transforms whose TRL trainer reads preference pairs (``chosen``/``rejected``): DPO, ORPO,
and a reward model (TRL's ``RewardTrainer``)."""


def _refuse_mismatched_rows(path: Path, spec: str, kind: str) -> None:
    """Rows of the wrong shape for the transform are refused here.

    Preference pairs on an SFT-path transform would raise ``KeyError: 'completion'``
    inside TRL's SFT data preparation, and rows without pairs on DPO ``KeyError:
    'chosen'``, both after the model and the reference measurement (exit 3). The first
    row decides: a dataset is one shape throughout. Unreadable rows stay the loader's
    to report.
    """
    try:
        with path.open(encoding="utf-8") as stream:
            row = json.loads(next((line for line in stream if line.strip()), "null"))
    except (OSError, ValueError):
        return
    if not isinstance(row, dict):
        return
    pair = "chosen" in row and "rejected" in row
    if (kind in _SFT_ROW_KINDS and pair) or (kind in _PAIR_KINDS and not pair):
        raise FlowError(
            f"transform.dataset: the rows of {spec!r} "
            f"{'are' if pair else 'are not'} preference pairs ('chosen' and "
            f"'rejected'), and transform.kind {kind!r} trains on "
            f"{'text or prompt/completion rows' if kind in _SFT_ROW_KINDS else 'preference pairs'}, "
            f"so its trainer cannot read them. Point transform.dataset at rows of the "
            f"other shape, or declare the transform that reads these. Nothing was run."
        )


def _refuse_ungradable_rows(path: Path, reward: str) -> None:
    """The recipe's reward (GRPO's, or the one on-policy distillation's held-out check grades
    by) reads each row's graded field (``probes.reward.reward_problem``): rows its rubric
    cannot grade are refused here, before any model work. Unreadable rows stay the loader's
    to report, as in :func:`_refuse_mismatched_rows`."""
    from actuator.probes.reward import reward_problem

    try:
        lines = path.read_text(encoding="utf-8").split("\n")
        rows = [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError):
        return
    problem = reward_problem(reward, [row for row in rows if isinstance(row, dict)])
    if problem is not None:
        raise FlowError(f"{problem}. Nothing was run.")


def looks_like_local_dataset_path(spec: str) -> bool:
    """Whether a dataset spec names a local file rather than a Hub id.

    The product's one definition: a data-file suffix, or a filesystem prefix. A
    string ending in ``.jsonl`` is a file, never a Hub dataset id (``owner/name``).
    """
    return spec.endswith((*SUFFIXES, ".json")) or spec.startswith(
        ("/", "./", "../", "~")
    )


def local_dataset_path(spec: str) -> Path | None:
    """The local file a ``transform.dataset`` names, or ``None`` for a Hub id.

    A spec that exists on disk is local, read from where it stands. A spec that
    does not exist but :func:`looks_like_local_dataset_path` is refused, naming
    the path it resolved to, rather than falling through to
    ``datasets.load_dataset``: a recipe run from another directory would then
    look its dataset up on the Hub instead of training on the declared file.
    Anything else is a Hub id and is returned as ``None`` for the caller to load.

    Relative paths resolve from the working directory — one base for every path
    a recipe holds, the one ``report:`` uses.
    """
    path = Path(spec).expanduser()
    if path.exists():
        return path
    if looks_like_local_dataset_path(spec):
        raise FlowError(
            f"transform.dataset: {spec!r} names a local file, and "
            f"{path.resolve()} does not exist. Relative paths resolve from the "
            f"directory actuator runs in ({Path.cwd()}); a path is never looked "
            f"up on the Hub. Run from the directory the path is relative to, or "
            f"declare an absolute path. A Hub dataset id is owner/name."
        )
    return None


def refuse_unidentified_gains(compiled: CompiledRecipe) -> None:
    """Refuse only gain declarations the shipped identifier cannot produce.

    A missing PI gain is pending calibration, not a document error:
    calibrate drives the declared zero-based knob with bounded PRBS, identifies
    it through the AHC tuner, and promotes gains only after the AUTHORIZE tier
    passes. Two shapes remain knowably impossible before a model is loaded and
    are refused here:

    * SIMC synthesizes PI, so an ungained law named ``p`` needs an operator
      override rather than silently discarding the identified integral term;
    * the shipped SISO model identifies the declared ``u=0 -> u=u_max`` plant.
      A non-zero lower bound needs an offset model the kernel does not claim.
    """
    if not compiled.ungained:
        return
    blockers: list[str] = []
    for cid in compiled.ungained:
        spec = compiled.recipe.controllers[cid]
        where = f"controllers.{cid}.gains"
        if spec.law != "pi":
            blockers.append(
                f"{where}: SIMC synthesizes PI gains, but controllers.{cid}.law is "
                f"{spec.law!r}. Declare gains explicitly; silently deleting the "
                f"identified integral term would be a different law."
            )
        knob = dict(compiled.config["knobs"][spec.knob])
        if abs(float(knob["min"])) > REACHABILITY_EPS:
            blockers.append(
                f"{where}: automatic plant identification requires controllers.{cid}."
                f"bounds to start at 0 (the shipped RLS plant is u=0 -> u=u_max), got "
                f"{list(spec.bounds)}. Declare gains explicitly; subtracting an "
                f"unmodelled offset would make the provenance false."
            )
    if blockers:
        raise CompileError("\n".join(blockers) + "\nNothing was run.")


@dataclass(frozen=True)
class StageRecord:
    """One flow stage, and what it cost. Rendered as the receipt's FLOW block."""

    name: str
    status: str
    seconds: float
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "seconds": self.seconds,
            "detail": self.detail,
        }


@dataclass
class Reference:
    """The untouched model, measured: the flow's ``baseline`` stage."""

    scores: dict[str, PackScore] = field(default_factory=dict)
    completions: dict[str, list[str]] = field(default_factory=dict)
    cached: bool = False
    key: str = ""
    device: str = ""
    dtype: str = ""
    """The numerics the untouched model was scored at, read off it as loaded (its reference
    file's ``device`` and ``dtype``): the trained model is scored at the same
    (:func:`_scoring_numerics`)."""
    heldout: HeldoutScore | None = None
    """The untouched model on the held-out rows, when the recipe declares ``heldout``."""
    placement: dict[str, Any] | None = None
    """Where the untouched model's weights sat as it was scored (``measure._placement``: the GPUs,
    and how much was in this computer's memory); ``None`` when the reference file records
    none."""
    batch: int | None = None
    """The rows (or prompts) the untouched model was scored at together (its reference file's
    ``batch``): ``evaluation.batch_size``, else one at a time where its placement put part of it
    in this computer's memory, else :data:`~actuator.eval.runtime.DEFAULT_BATCH_SIZE`
    (``measure.measure``). The trained model is scored at the same (:func:`_final_measurement`)."""
    measured: dict[str, Any] = field(default_factory=dict)
    """The measurement as the measurement process returned it (its ``heldout`` answers feed
    the receipt's side-by-side examples)."""
    note: str = ""
    """What the baseline stage says beside the scores about where they came from
    (:func:`baseline`): read from the copy kept on this computer, or measured again because a
    kept copy could not be used, and why; empty when the run's own copy was read or nothing was
    kept."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "cached": self.cached,
            "scores": {name: s.as_dict() for name, s in self.scores.items()},
        }


# ---------------------------------------------------------------------------
# baseline
# ---------------------------------------------------------------------------


def _scorers(
    recipe: ApplianceRecipe, compiled: CompiledRecipe, packs: Mapping[str, ProbePack]
) -> dict[str, Any]:
    """What both gate measurements score (``actuator.adapters.trl.measure``'s spec): the
    declared packs, the held-out plan (:func:`actuator.eval.heldout.plan`) and the lm-eval
    tasks. The plan is made from the split as it is on disk, before the original model's
    measurement and again after training, by the read that takes a split part's rows as the data
    step wrote them (``rows.validate``): the split holds its images, named by their bytes'
    SHA-256, and nothing the rows name is read again there. A split that is no longer the data
    step's (its ``split.json`` or its unseen part removed during the run), which
    :func:`refuse_before_spending` found in place before anything was spent, is refused here, so
    the gate is never handed a held-out check with nothing measured."""
    probes = dict.fromkeys(compiled.probes)
    planned = heldout_check.plan(recipe) if HELDOUT in probes else None
    if HELDOUT in probes and planned is None:
        raise FlowError(
            f"{recipe.transform.dataset}: the split this run read at its start is no longer as "
            f"the data step wrote it (its split.json or one of its parts was removed or changed "
            f"during the run), so there are no held-out rows to judge on. Write the split again "
            f"(actuator train, or actuator data split) and run it again. Nothing was judged."
        )
    return {
        "packs": list(packs),
        "heldout": planned,
        "lm_eval": [task for task in map(lm_eval_task, probes) if task is not None],
    }


def _packs_only(packs: Mapping[str, ProbePack]) -> dict[str, Any]:
    return {"packs": list(packs), "heldout": None, "lm_eval": []}


def _measurement_batch(recipe: ApplianceRecipe) -> int:
    """The batch size the recipe asks the measurements for, the cache key's:
    ``evaluation.batch_size``, else the default (``actuator.eval.runtime.DEFAULT_BATCH_SIZE``).
    The batch both measurements ran at is the untouched model's (:attr:`Reference.batch`), which
    is this unless its placement spilled past the GPUs with none declared (``measure.measure``)."""
    from actuator.eval.runtime import DEFAULT_BATCH_SIZE

    return recipe.evaluation.batch if recipe.evaluation is not None else DEFAULT_BATCH_SIZE


def _cache_key(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any] | None = None,
) -> str:
    """Content-addressed: model, seed, decoding, the batch size, every pack's own digest,
    the held-out rows and how they are scored, the lm-eval tasks with lm-eval's version, and the
    installed torch and transformers, which compute every score.

    A cache keyed on the model name alone would serve a reference measured with a
    different probe set or a different generation length, and the ship-gate would
    compare two numbers that were never comparable. Every input that can change a
    score is in the key. A reward is not: the held-out reward check caches the greedy
    completions and grades both models at gate time (``measure.grade``). The measurement is kept
    beyond the run's folder (:func:`baseline`), so the libraries are in the key, and the held-out
    plan carries the bytes of the files its rows only name (``heldout.plan``'s ``content``) and,
    for a container task set, the settings and library versions it is played with.
    """
    import hashlib
    from importlib.metadata import PackageNotFoundError, version

    def installed(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    scorers = scorers or _packs_only(packs)
    lm_eval = installed("lm_eval") if scorers["lm_eval"] else None
    payload = json.dumps(
        {
            "model": _declared_source(recipe, "model"),
            "libraries": {name: installed(name) for name in ("torch", "transformers")},
            # Unlike a locator, each identity names the bytes preparation resolved. The whole
            # record is written into the cache document and receipt; the declared locators
            # below keep one cache entry per declaration, and these identities prevent one
            # declaration from aliasing changed bytes.
            "original_sources": {
                role: record["identity"]
                for role, record in sorted(_reference_source_records(recipe).items())
            },
            "seed": recipe.run.seed,
            "max_new_tokens": DECODE_LENGTH,
            # The one measurement path, named in the key so that a cache written by a different
            # measurement path is re-measured, not served: adapters/trl/measure in its own process,
            # packs by appliance.generate_with in batches; held-out rows in the chat form where
            # the model has a template, cut from the prompt's start, unscored rows left out;
            # answers and scored rows bounded by the model's context where it has an end, a
            # declared length with no rotary parameters (measure._context);
            # lm-eval on the loaded model with the prompts in its digest, its items on the
            # task's first-listed measure, tool rows rendered with their tools; held-out NLL
            # summed by Liger's fused linear cross-entropy on CUDA (measure._fused_completion_nll)
            # only for the dense families of schema.DENSE_UNSCALED_MODEL_TYPES and only where the
            # head sits on a GPU, every other model by the plain scorer (the fused scorer applies
            # no head multiplier, such as Falcon-H1's); a model larger than the GPUs placed on
            # them first, a tenth of each GPU kept free, and the rest in this computer's memory
            # (measure._spread), then scored one row at a time unless a batch is declared
            # (lm-eval's Transformers default, measure.measure); a chat template cloned after
            # that placement where the GPUs hold the whole model (on the GPU), and before it
            # only where the model spills (in this computer's memory, so its new rows come from
            # the CPU's generator); the held-out scorer each measurement used recorded in its
            # heldout (scorer), which the receipt shows for both ends, and the batch recorded in
            # the reference and given to the trained model's measurement.
            "generation": "measure, batched, 11",
            "batch_size": _measurement_batch(recipe),
            "tokenizer": _declared_source(recipe, "tokenizer"),
            # The run's chat template, cloned onto the untouched model for its measurement, as
            # declared (a pinned id names its bytes; the measurement gets the resolved path);
            # only when declared.
            **(
                {"chat_template": _declared_source(recipe, "chat_template")}
                if recipe.trainer_settings.chat_template
                else {}
            ),
            # The load options both ends of the gate take (model_args), the same rule.
            **({"model_args": dict(recipe.model_args)} if recipe.model_args else {}),
            "evaluation": None if recipe.evaluation is None else asdict(recipe.evaluation),
            "numerics": list(_scoring_numerics(recipe)),
            "packs": {name: pack.digest() for name, pack in sorted(packs.items())},
            "heldout": _keyed_plan(scorers["heldout"]),
            "lm_eval": {"tasks": scorers["lm_eval"], "version": lm_eval},
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _keyed_plan(planned: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The held-out plan as the kept measurement's key holds it: each image a row names by its
    file's name, which is the SHA-256 of its bytes (the split stores each image under it,
    ``rows.write_split``), never by the folder of the run that wrote the split, so a run with
    another ``--out`` finds the measurement kept for the same rows and images; the plan's
    ``content`` digests those bytes as well. Any other plan is keyed as it is."""
    rows = (planned or {}).get("rows") or ()
    if not any(isinstance(row, Mapping) and row.get("images") for row in rows):
        return planned
    named = [
        {**row, "images": [Path(str(file)).name for file in row["images"]]}
        if isinstance(row, Mapping) and row.get("images")
        else row
        for row in rows
    ]
    return {**planned, "rows": named}


def baseline(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    run_dir: Path,
    *,
    use_cache: bool = True,
    scorers: Mapping[str, Any] | None = None,
    log: Path | None = None,
) -> Reference:
    """Score every declared probe pack on the untouched model (its measurement's output to
    ``log`` when given, :func:`run_measurement`).

    **The cached reference is authenticated, not merely addressed.** The key is
    content-addressed over model, seed, decoding length and every pack's digest —
    every input that can change a score — but an address is not over the file's
    **own contents**, and the cache is an ordinary file in an operator-writable
    directory that the entire ship-gate is measured against. Unauthenticated,
    editing the completions of a certified run would flip ``CERTIFIED -> BLOCKED``
    from a text edit, and because the evidence bundle hashes the file *after* it is
    read, ``actuator explain`` would then report zero integrity mismatches. The
    acceptance rule would be safe and the evidence it was applied to would not.

    ``digest`` closes it: the measurements are hashed on write and re-hashed on
    read, and a mismatch is a **re-measurement**, not a refusal — a cache that
    cannot be trusted is a cache miss, and making it fatal would strand an
    operator whose disk did something ordinary.

    **Kept twice: in the run's folder and on this computer.** ``run_dir`` (the report root,
    :func:`reference_cache_dir`) holds the copy the run uses, which its receipt's evidence hashes
    and names relative to the run, so a moved run folder keeps its evidence. Beside it the same
    bytes are kept under the same name in :func:`_kept_measurements`, so a run reporting anywhere
    else on this computer finds them. The run's own copy is read first; failing that, the
    computer's copy is checked and its bytes written whole into the run's folder, which is the
    copy the run then uses; failing both, the model is measured, and the measurement written into
    the run's folder and then the computer's. A copy that cannot be read, or whose content does
    not match its key, is passed over and the run measures again; the warning, and the baseline
    stage's detail (:attr:`Reference.note`), say so. Every write lands whole
    (:func:`_write_whole`), so two runs that reach one key at once each end with a whole
    measurement and a reader never finds half of one. ``use_cache`` ``False`` (``--no-cache``)
    measures, and the measurement replaces both copies.

    ``scorers`` (:func:`_scorers`) adds the held-out rows and lm-eval tasks to the packs;
    without it the packs alone are measured.
    """
    recipe = _bind_original_sources(recipe)
    scorers = scorers or _packs_only(packs)
    key = _cache_key(recipe, packs, scorers)
    # A teacher affects training, not the untouched student's reference scores. Keep cache
    # addressing and acceptance on the sources the reference measurement actually consumes.
    sources = _reference_source_records(recipe)
    model = _declared_source(recipe, "model")
    name = f"reference-{key}.json"
    own, kept = Path(run_dir) / name, _kept_measurements() / name
    passed: list[str] = []
    for path in (own, kept) if use_cache else ():
        try:
            if not path.is_file():
                continue
            data = path.read_bytes()
            measured, fields = _kept_measurement(data, key, model, sources)
        except (OSError, ValueError) as exc:
            reason = (exc.strerror or str(exc)) if isinstance(exc, OSError) else str(exc)
            passed.append(f"the measurement kept at {path} could not be used ({reason})")
            logger.warning("%s", passed[-1])
            continue
        if path == kept:  # the run's folder holds the copy it uses and its receipt names
            _write_whole(own, data)
        note = f"read from the measurement kept on this computer at {kept}" if path == kept else ""
        return _reference(
            recipe, packs, scorers, measured, cached=True, key=key, note=note, **fields
        )

    measured = _measure_untouched(recipe, scorers, log)
    device, dtype = measured["numerics"]
    payload = json.dumps(
        {
            "key": key,
            "model": model,
            "original_sources": sources,
            # Read off the model that produced the completions, not the declaration.
            "device": device,
            "dtype": dtype,
            # Where its weights sat: the GPUs, and any share in this computer's memory.
            "placement": measured.get("placement"),
            # The rows scored together, which the trained model's measurement takes.
            "batch": measured["batch"],
            "digest": _measurement_digest(measured),
            "completions": measured["completions"],
            "heldout": measured["heldout"],
            "lm_eval": measured["lm_eval"],
        },
        indent=1,
    ).encode()
    _write_whole(own, payload)
    try:
        _write_whole(kept, payload)
    except OSError as exc:  # the run's own copy stands; the next run elsewhere measures again
        logger.warning(
            "the measurement of the original model could not also be kept on this computer at "
            "%s (%s); a run reporting to another folder will measure it again",
            kept,
            exc.strerror or exc,
        )
    return _reference(
        recipe,
        packs,
        scorers,
        measured,
        cached=False,
        key=key,
        device=device,
        dtype=dtype,
        placement=measured.get("placement"),
        batch=measured["batch"],
        note=f"measured again: {'; '.join(passed)}" if passed else "",
    )


def _kept_measurements() -> Path:
    """The folder on this computer where the original model's measurements are kept for every
    run, whatever folder it reports to (:func:`baseline`): ``measurements`` in ``ACTUATOR_HOME``,
    else in ``~/Actuator`` (``recipes.hardware.home``), the folder the command line and the app
    already share."""
    from actuator.recipes.hardware import home

    return home() / "measurements"


def _kept_measurement(
    data: bytes, key: str, model: str, sources: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A kept measurement's bytes, checked: ``(measured, fields)``, the measurement as the
    measurement process returned it and the :class:`Reference` fields it recorded (``device``,
    ``dtype``, ``placement``, ``batch``). ``ValueError`` when the bytes are not a whole
    measurement, their content does not match the digest recorded with it, or they record
    another key, model or source than the run's: a copy that is not exactly what was written
    for this key is never used."""
    raw = json.loads(data)
    try:
        measured = {
            "completions": {name: list(texts) for name, texts in raw["completions"].items()},
            "heldout": raw.get("heldout"),
            "lm_eval": dict(raw.get("lm_eval") or {}),
        }
        fields = {
            "device": str(raw["device"]),
            "dtype": str(raw["dtype"]),
            "placement": raw.get("placement"),
            "batch": int(raw["batch"]),
        }
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"it is not a whole measurement: {type(exc).__name__} {exc}") from None
    recorded, actual = str(raw.get("digest", "")), _measurement_digest(measured)
    if recorded != actual:
        raise ValueError(f"its content is {actual}, and {recorded or 'no digest'} was recorded")
    if raw.get("key") != key or raw.get("model") != model or raw.get("original_sources") != sources:
        raise ValueError("it records another key, model or source than this run's")
    return measured, fields


def _write_whole(path: Path, payload: bytes) -> None:
    """``payload`` written to ``path`` so that a reader never finds it half written: into a file
    of its own beside ``path``, named afresh by each writer, then renamed over ``path``
    (``os.replace``: atomic within one folder on POSIX and Windows), the rename that atomic
    writers make (Python's ``os.replace`` documentation). Two writers each rename a whole file,
    and the last one stays; a reader that opened the old file reads it whole."""
    import uuid

    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        staged.write_bytes(payload)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def measure_reference(
    recipe: ApplianceRecipe,
    out_dir: Path,
    *,
    use_cache: bool = True,
    verbose: bool = False,
    log: Path | None = None,
) -> ApplianceRecipe:
    """The original model's measurement (:func:`baseline`, in its stock process), written to
    the reference cache in ``out_dir`` and nothing else of the run's: the report directory
    (``--out``, else the recipe's ``report:``; never a ``--new-run-id`` branch,
    :func:`reference_cache_dir`), with the same bytes kept on this computer for runs reporting
    elsewhere (:func:`_kept_measurements`), or read from there when ``out_dir`` holds none.

    The launching process calls it before it starts the training stage (:data:`TRAINING_STAGE_ENV`,
    every engine and every ``--gpus``; Axolotl's rule of one-process preparation
    first, ``axolotl preprocess`` before training, its ``docs/getting-started.qmd:147-155`` and
    ``docs/cli.qmd:57-66`` at 1f1eb05). The training stage's :func:`baseline` then finds the
    cache, content-addressed (:func:`_cache_key`, the same recipe on the same machine), and reads
    it, and so does :func:`after_training`; under ``--gpus N`` the writer rank starts with its
    peers instead of measuring for minutes while they wait at their first collective under the
    process group's timeout. ``use_cache`` is ``False`` for ``--no-cache``, which then
    re-measures here, once; the training stage reads what this wrote. Its refusals are the
    measurement's own, raised in the launching process (exit 2). The run's first step,
    :func:`download`, runs here first, so a launch downloads in this one process. The two
    stages' records (download, baseline) are kept in this process for :func:`after_training`'s
    receipt (:data:`_PREPARED`). ``verbose`` (``--verbose``) prints each stage's line as it ends,
    ``[actuator] download: ...`` and ``[actuator] baseline: ...``. ``log``: the measurement
    process's output goes there (:func:`run_measurement`). The run's :data:`PHASES_FILE` starts
    here, empty, in the run directory this process claimed (:data:`_CLAIMED`)."""
    run_dir = _CLAIMED.pop() if _CLAIMED else None
    root = Path(out_dir).resolve()
    if run_dir is not None and root not in (run_dir.resolve(), run_dir.resolve().parent):
        run_dir = None  # a claim of another report directory's run in this process: not this one
    if run_dir is not None:
        (run_dir / PHASES_FILE).write_text("", encoding="utf-8")  # an earlier attempt's go
    started = time.perf_counter()
    fetched: dict[str, tuple[int, int]] = {}  # each model's bytes written and bytes to write
    _phase(run_dir, "download", "started", (0, 0))
    download(recipe, on_bytes=_byte_rows(run_dir, fetched))
    _phase(run_dir, "download", "done", _summed(fetched))
    recipe = _bind_original_sources(recipe)
    stages = [
        StageRecord("download", "completed", time.perf_counter() - started, _download_detail(recipe))
    ]
    _say(verbose, f"download: {stages[-1].detail}")
    compiled = compile_recipe(recipe)
    packs = {name: load_pack(name) for name in dict.fromkeys(compiled.probes) if is_pack(name)}
    started = time.perf_counter()
    _phase(run_dir, "measure_original", "started")
    reference = baseline(
        recipe, packs, Path(out_dir), use_cache=use_cache,
        scorers=_scorers(recipe, compiled, packs), log=log,
    )
    _phase(run_dir, "measure_original", "done")
    stages.append(
        StageRecord(
            "baseline",
            "cached" if reference.cached else "measured",
            time.perf_counter() - started,
            _baseline_detail(reference),
        )
    )
    _say(verbose, f"baseline: {stages[-1].detail}")
    _PREPARED[:] = stages
    return recipe


_PREPARED: list[StageRecord] = []
"""The download and baseline stages as :func:`measure_reference` last ran them in this process:
the launching process runs both, and :func:`after_training`, in the same process, puts them
first on the receipt's stage list and clears them."""


def reference_was_cached() -> bool:
    """Whether :func:`measure_reference`, as it last ran in this process, read the original
    model's scores from the cache rather than measuring them (its baseline stage's status), for
    the launcher's line to say what happened."""
    return bool(_PREPARED) and _PREPARED[-1].name == "baseline" and _PREPARED[-1].status == "cached"


def _byte_rows(
    run_dir: Path | None, fetched: dict[str, tuple[int, int]]
) -> Callable[[str, int, int], None] | None:
    """What :func:`download` reports each model's bytes to (``methods.pinned_snapshot``'s
    ``on_bytes``, with the model's role first): kept in ``fetched``, and written to
    :data:`PHASES_FILE` in ``run_dir`` as a ``download`` row of every model's bytes so far, at
    most one a second, under a lock, since huggingface_hub downloads the files in threads
    (``hf_thread_map``). ``None`` without a run directory."""
    if run_dir is None:
        return None
    lock = threading.Lock()
    last = [time.monotonic()]  # the download's started row

    def on_bytes(role: str, done: int, total: int) -> None:
        with lock:
            fetched[role] = (done, total)
            if time.monotonic() - last[0] >= 1:
                last[0] = time.monotonic()
                _phase(run_dir, "download", "started", _summed(fetched))

    return on_bytes


def _summed(fetched: Mapping[str, tuple[int, int]]) -> tuple[int, int]:
    """Every model's ``(bytes written, bytes to write)``, summed."""
    return sum(done for done, _ in fetched.values()), sum(total for _, total in fetched.values())


def download(
    recipe: ApplianceRecipe, *, on_bytes: Callable[[str, int, int], None] | None = None
) -> None:
    """The run's first step: the model's files at its pinned revision, and the teacher's when
    the recipe names one, fetched into the Hub cache before anything is measured
    (``methods.pinned_snapshot``, with the weights the engine's loader reads:
    ``methods.HF_WEIGHTS`` for every engine but mlx, ``adapters.mlx.MLX_WEIGHTS`` for mlx), so
    every later load reads the cache. Axolotl's order: prepare in one process first,
    then train. :func:`measure_reference` runs it first, and the launching process calls it
    before it starts a vLLM server.

    Every failure in the fetch is one plain refusal, exit 2, by the one rule for every fetch,
    which does not take every failure for the network's or the disk's:
    ``errors.plain_error``'s sentence where it names the failure (a
    gated or private model, a wrong name, offline without the cache, the network, a full
    disk: its sentences name ``hf auth login``, ``HF_HUB_OFFLINE`` and ``HF_HOME``), else the
    library's own message with the network-and-disk advice. The fetch catches every exception
    and leaves the naming to that one mapping, never a class test of its own: hf_xet 1.6.0
    re-raises a failed transfer as a builtin ``RuntimeError``
    (``xet_pkg/src/xet_session/file_download_group.rs:364``, ``xet_pkg/src/error.rs:315-316``),
    which the mapping names by its HTTP client's own text, the network's (``hub_unreachable``) or
    a full disk's, so its signed address never reaches the sentence. ``on_bytes(role, done,
    total)``: where each model's fetch reports its bytes (:func:`_byte_rows`)."""
    from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot

    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import MLX_WEIGHTS as weights
    else:
        weights = HF_WEIGHTS
    for role, model in _models(recipe):
        try:
            report = None if on_bytes is None else functools.partial(on_bytes, role)
            pinned_snapshot(model, weights, on_bytes=report)
        except ActuatorRefusal:  # the fetch's own refusal (a repo with no weights it loads)
            raise
        except Exception as exc:  # the fetch's every failure; plain_error names the cause
            message = " ".join(str(exc).split()).rstrip(".") or type(exc).__name__
            # The subject names the repository where the library cannot (huggingface_hub
            # fills an error's repo_id only from /api/ URLs).
            sentence = plain_error(exc, subject=f"the {role} {model}")
            if sentence is None:
                raise FlowError(
                    f"Could not download {model}: {message}. Check the network and the free "
                    f"disk, then run again."
                ) from exc
            record = refusal_record(exc)  # the same mapping's code, facts and remedies
            raise FlowError(
                sentence,
                code=record["code"],
                facts={**record["facts"], role: model},
                remedies=record["remedies"],
            ) from exc


def _bind_original_sources(recipe: ApplianceRecipe) -> ApplianceRecipe:
    """Resolve and identify the original's and optional teacher's sources before launch.

    The model and teacher include the weights their loaders read. An explicit tokenizer and chat
    template need only their loader files; the default tokenizer shares the model's binding. Equal
    declared sources share one already-computed binding, which also avoids hashing a local model
    directory again when it supplies another role.
    """
    if recipe.original_sources:
        return recipe
    from actuator.adapters.trl.methods import HF_WEIGHTS, source_binding

    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import MLX_WEIGHTS as weights
    else:
        weights = HF_WEIGHTS

    model = source_binding(recipe.model, weights)
    by_locator = {recipe.model: model}

    def binding(spec: str, source_weights: Sequence[str] = ()) -> dict[str, str]:
        found = by_locator.get(spec)
        if found is None:
            found = source_binding(spec, source_weights)
            by_locator[spec] = found
        return {**found, "declared": spec}

    teacher = recipe.transform.teacher_model
    sources = {
        "model": model,
        "tokenizer": binding(recipe.tokenizer or recipe.model),
        **(
            {"chat_template": binding(recipe.trainer_settings.chat_template)}
            if recipe.trainer_settings.chat_template is not None
            else {}
        ),
        **({"teacher": binding(teacher, weights)} if teacher is not None else {}),
    }
    return recipe.bind_original_sources(sources)


def _bind_handed_off_sources(recipe: ApplianceRecipe) -> ApplianceRecipe:
    """Apply the parent's source binding to the recipe independently loaded by a child."""
    raw = os.environ.get(ORIGINAL_SOURCES_ENV)
    if raw is None:
        return recipe
    try:
        sources = json.loads(raw)
        if not isinstance(sources, Mapping):
            raise TypeError("the record is not a mapping")
        return recipe.bind_original_sources(sources)
    except (TypeError, ValueError) as exc:
        raise FlowError(
            f"The training stage received an invalid source-binding record ({exc}), so it "
            "cannot prove it is loading the sources the parent prepared. Nothing was trained."
        ) from exc


def _source_records(recipe: ApplianceRecipe) -> dict[str, dict[str, str]]:
    """The bound source record as an ordinary JSON mapping; bind for direct baseline callers."""
    if not recipe.original_sources:
        recipe = _bind_original_sources(recipe)
    return {role: dict(record) for role, record in recipe.original_sources.items()}


def _reference_source_records(recipe: ApplianceRecipe) -> dict[str, dict[str, str]]:
    """Bound sources whose bytes can change the untouched student's reference scores."""
    sources = _source_records(recipe)
    return {
        role: sources[role] for role in ("model", "tokenizer", "chat_template") if role in sources
    }


def _declared_source(recipe: ApplianceRecipe, role: str) -> str:
    record = recipe.original_sources.get(role)
    if record is not None:
        return str(record["declared"])
    if role == "tokenizer":
        return recipe.tokenizer or recipe.model
    if role == "chat_template":
        return str(recipe.trainer_settings.chat_template)
    return recipe.model


def _models(recipe: ApplianceRecipe) -> list[tuple[str, str]]:
    """``(role, model)`` for what :func:`download` fetches: the model, and the teacher when the
    recipe names one."""
    teacher = recipe.transform.teacher_model
    return [("model", recipe.model), *([("teacher", teacher)] if teacher else [])]


def _download_detail(recipe: ApplianceRecipe) -> str:
    """The download stage's detail: each model in the Hub cache, or a ``local folder`` for a
    model given as a directory, which :func:`download` leaves where it is
    (``methods.pinned_snapshot`` returns an existing path as it is)."""
    return ", ".join(
        f"{model} (local folder)"
        if Path(hub_source(model)[0]).expanduser().exists()
        else f"{model} in the cache"
        for _role, model in _models(recipe)
    )


def _reference(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any],
    measured: dict[str, Any],
    **fields: Any,
) -> Reference:
    scores, heldout = _scored(recipe.transform.reward, packs, scorers, measured)
    broken = (
        0
        if heldout is None
        else sum(1 for value in heldout.values if value is not None and not math.isfinite(value))
    )
    if broken:  # the original was not measured on those rows: nothing to compare against
        device, dtype = fields["device"], fields["dtype"]
        raise FlowError(
            f"The original model's scores on {broken} of your {heldout.n} held-out examples are "
            f"not numbers (scored on {device} in {dtype}), so there is nothing to compare the "
            f"trained model with. This is usually a precision overflow: declare training.dtype: "
            f"bfloat16 or float32 to measure in another precision, or use another model. "
            f"Nothing was trained."
        )
    return Reference(
        scores=scores, completions=measured["completions"], heldout=heldout,
        measured=measured, **fields,
    )


def _measurement_digest(measured: Mapping[str, Any]) -> str:
    import hashlib

    payload = json.dumps(
        {key: measured[key] for key in ("completions", "heldout", "lm_eval")}, sort_keys=True
    )
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def _scored(
    reward: str | None,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any],
    measured: Mapping[str, Any],
) -> tuple[dict[str, PackScore], HeldoutScore | None]:
    """One model's measurement, scored: each pack by its rubric; each lm-eval task's 0/1
    outcome per document as one ``PackScore`` under its spec (``lm-eval:<task>``), paired
    item by item like a pack's; the held-out rows as a ``HeldoutScore``, the reward check's
    completions graded here by ``reward`` (the recipe's ``transform.reward``,
    ``measure.grade``): one greedy answer per row, or with ``evaluation.samples`` each row's
    mean over its sampled answers, with pass@k beside it (``heldout.pass_at_k``). ``reward`` is
    read for the ``reward`` check alone: a container task set's check is ``task_reward``, whose
    values are the rewards its tasks' own tests gave (``environments.play``), taken as they are,
    so a task set's recipe, which names no reward, never reaches a reward function."""
    scores = {name: packs[name].score(list(measured["completions"][name])) for name in packs}
    for task, found in measured["lm_eval"].items():
        items = found["items"]
        if items is None:
            # The measure the task lists first gave a number per question that is not right
            # or wrong (truthfulqa_mc2's probability): knowable only from the logged samples;
            # every first measure that is no number per question is refused before spending.
            raise FlowError(
                f"{LM_EVAL}{task} scores each question on a scale rather than right or wrong "
                f"on the measure it lists first, so the gate cannot compare the two models "
                f"question by question. Judge with a task scored right or wrong per question "
                f"(gsm8k, for example), with heldout, or with a probe pack."
            )
        scores[LM_EVAL + task] = PackScore(
            pack=LM_EVAL + task, n=len(items), scored=len(items), hits=int(sum(items)),
            per_probe=tuple(items), digest=found["digest"],
        )
    raw = measured["heldout"]
    if raw is None:
        return scores, None
    values, passes = raw.get("values"), {}
    if raw["metric"] == "reward":
        from actuator.adapters.trl.measure import grade

        plan, samples = scorers["heldout"], int(raw.get("samples") or 1)
        asked = {**plan, "rows": [row for row in plan["rows"] for _ in range(samples)]}
        flat = grade(str(reward), asked, raw)
        groups = [flat[start : start + samples] for start in range(0, len(flat), samples)]
        values = [sum(group) / samples for group in groups]
        passes = heldout_check.pass_at_k(groups)
    return scores, HeldoutScore(raw["metric"], tuple(values), tuple(raw["answers"]), passes)


def _refusals_block(
    original: Mapping[str, PackScore], trained: Mapping[str, PackScore]
) -> dict[str, Any] | None:
    """The receipt's ``refusals`` block (:data:`~actuator.eval.spec.REFUSALS`, reported beside
    the verdict and never gated): the share of the pack's requests each model declined
    (``original``, ``trained``) and how many requests there were (``n``); ``None`` when the
    pack was not measured."""
    if REFUSALS not in trained:
        return None
    return {
        "original": original[REFUSALS].fraction,
        "trained": trained[REFUSALS].fraction,
        "n": trained[REFUSALS].n,
    }


def _measure_untouched(
    recipe: ApplianceRecipe, scorers: Mapping[str, Any], log: Path | None = None
) -> dict[str, Any]:
    """The untouched model, measured in the stock measurement process (:func:`_measure`, its
    output to ``log`` when given) at
    the numerics the run scores in (:func:`_scoring_numerics`); its ``numerics`` are the
    device and dtype read off the model as loaded. ``training.chat_template`` reaches the
    measurement as training clones it: the path or Hub id ``appliance.template_source``
    resolves it to (TRL's ``clone_chat_template`` takes no revision, so a pinned
    ``owner/repo@revision`` is that revision's files)."""
    from actuator.adapters.trl.appliance import template_source

    return _measure(
        recipe, scorers, model=recipe.model, tokenizer=recipe.tokenizer,
        numerics=_scoring_numerics(recipe), what="the original model", log=log,
        chat_template=template_source(recipe),
    )


def _final_measurement(
    recipe: ApplianceRecipe,
    scorers: Mapping[str, Any],
    model_dir: Path,
    numerics: tuple[str, str | None],
    batch: int | None = None,
    log: Path | None = None,
) -> dict[str, Any]:
    """The trained model's written bytes, measured by the process and code path that
    measured the untouched model (:func:`_measure`, its output to ``log`` when given), at
    ``numerics``
    (:func:`_scoring_numerics`, the untouched model's), at ``batch`` (:attr:`Reference.batch`,
    the untouched model's, whatever this model's own placement; ``None``: the measurement's own
    rule) and the ``evaluation:`` profile; for a pack with harmless prompts (``refusals``), with
    its KL to the untouched model on them."""
    kl = [name for name in scorers["packs"] if load_pack(name).harmless]
    return _measure(
        recipe, scorers, model=str(model_dir), tokenizer=None, numerics=numerics,
        what="the trained model", log=log,
        **({"kl": {"against": recipe.model, "packs": kl}} if kl else {}),
        **({"batch": batch} if batch is not None else {}),
    )


def _measure(
    recipe: ApplianceRecipe,
    scorers: Mapping[str, Any],
    *,
    model: str,
    tokenizer: str | None,
    numerics: tuple[str, str | None],
    what: str,
    log: Path | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """:func:`run_measurement` of ``model`` for ``recipe``: its seed, ``evaluation:``
    profile and ``model_args`` (every load of the model takes them, as training's do),
    ``scorers`` and ``extra`` (``chat_template``, ``kl``); its output to ``log`` when given."""
    device, dtype = numerics
    spec = {
        "model": model,
        "tokenizer": tokenizer,
        "seed": recipe.run.seed,
        "device": device,
        "dtype": dtype,
        "profile": None if recipe.evaluation is None else asdict(recipe.evaluation),
        "model_args": dict(recipe.model_args),
        **scorers,
        **extra,
    }
    return run_measurement(spec, what, log=log)


class ChildFailed(ActuatorDefect):
    """A process :func:`run_measurement` started ended badly, its output in ``log`` (the run's log,
    given without ``-v``): ``ended`` says which and how, for the sentence the CLI prints under the
    file's last lines (``cli/launch._crashed``). Exit 3 like any defect: the verdict is unknown."""

    def __init__(self, what: str, code: int, log: Path) -> None:
        self.log = log
        self.ended = (
            f"{what} was stopped from outside it (signal {-code})"
            if code < 0
            else f"{what} ended with an error"
        )
        super().__init__(f"{self.ended}; its output is in {log}")


def run_measurement(
    spec: Mapping[str, Any],
    what: str,
    *,
    doing: str = "Measuring",
    log: Path | None = None,
) -> dict[str, Any]:
    """One gate measurement in a fresh stock process (``actuator.adapters.trl.measure``),
    the same for every engine: the training process may hold kernels no artifact runs
    (Liger's patch, the FlashAttention it trained with, Unsloth's import-time patches), and
    neither end of the gate is measured under them. The merge a LoRA run under FSDP2 or on a
    4-bit base needs before its final measurement runs the same way (a ``merge`` spec,
    ``doing="Merging"``, :func:`after_training`): a CUDA context lives until its process exits,
    and one held by this process would leave the trained model's measurement less free GPU
    memory than the untouched model's had.

    The process inherits this one's environment (``CUDA_VISIBLE_DEVICES``, ``HF_HOME``,
    offline flags) but its distributed variables (:data:`_DISTRIBUTED_ENVIRONMENT`), whoever
    set them: a ``--gpus N`` launch, or TRL's vLLM colocate mode, which sets them in the
    training process even on one process. The measurement is one process, never a rank of
    the training's process group, which lm-eval's or accelerate's state would join from
    ``LOCAL_RANK`` and ``WORLD_SIZE``. A measurement it refuses (an
    lm-eval task it cannot run, or a failure the user can fix, in plain words) is a refusal,
    said as ``"<doing> <what>: <sentence>"``; one that fails otherwise is a defect, not a
    refusal: the verdict is unknown. The result carries ``seconds``, the process's wall time.

    With ``log`` (the run's log, ``cli/launch.TRAINING_LOG``, given without ``-v``) the process's
    output is appended to that file, after what this process has written there, and a defect is
    :class:`ChildFailed`, which names the file; without it the output is held and the defect
    carries all of it.

    A measurement that plays a container task set's tasks runs in the run's task folder, and the
    task containers it started are removed once its process has ended, however it ended
    (``cli/launch.task_folder``, ``after_playing``)."""
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory(prefix="actuator-measure-") as work:
        out = Path(work) / "measured.json"
        spec = {**spec, "out": str(out)}
        # A file, not an argument: one argument is capped (128 KiB on Linux), and a
        # profile's grammar schemas or the held-out rows can exceed it.
        spec_file = Path(work) / "spec.json"
        spec_file.write_text(json.dumps(spec))
        command = [sys.executable, "-m", "actuator.adapters.trl.measure", str(spec_file)]
        import contextlib

        from actuator.cli import launch

        # A container task set's measurement plays its tasks in the run's task folder, and the
        # task containers it left are removed once it has ended, however it ended
        # (launch.task_folder, launch.after_playing).
        plays = (spec.get("heldout") or {}).get("metric") == heldout_check.TASK_REWARD
        environment = {
            **{
                key: value
                for key, value in os.environ.items()
                if key not in _DISTRIBUTED_ENVIRONMENT
                and not key.startswith(_DISTRIBUTED_PREFIXES)
            },
            **(launch.playing() if plays else {}),
        }
        started = time.perf_counter()
        if log is not None:
            sys.stdout.flush()  # what this process wrote to the same file comes first
            sys.stderr.flush()
        # subprocess.run's call, but for its end when interrupted: it kills the process 0.25 s
        # after a Ctrl-C, and at once on any other exception, before the process ends on its own
        # terms (measure.main takes a SIGTERM as Ctrl-C); a stop leaves it launch._call's time to
        # end instead (launch._stop).
        with (
            log.open("ab") if log is not None else contextlib.nullcontext() as output,
            subprocess.Popen(
                command,
                stdout=subprocess.PIPE if output is None else output,
                stderr=subprocess.PIPE if output is None else subprocess.STDOUT,
                text=output is None,
                env=environment,
            ) as process,
        ):
            try:
                stdout, stderr = process.communicate()
            finally:
                try:
                    launch._stop(process, timeout=60)  # nothing to do once it has ended
                finally:
                    if plays:
                        launch.after_playing()
        done = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        result = json.loads(out.read_text()) if out.is_file() else {}
        if "refused" in result:
            # The process's own refusal's record, under "refusal" beside the sentence, keeps its
            # code (out of memory while measuring) across the process boundary.
            record = result.get("refusal") or {}
            raise FlowError(
                f"{doing} {what}: {result['refused']}",
                code=record.get("code"),
                facts=record.get("facts"),
                remedies=record.get("remedies", ()),
            )
        if done.returncode != 0 and log is not None:
            raise ChildFailed(f"{doing.lower()} {what}", done.returncode, log)
        if done.returncode != 0:
            raise ActuatorDefect(
                f"{doing} {what}: its process exited {done.returncode}\n"
                f"its stdout:\n{done.stdout}\n"
                f"its stderr:\n{done.stderr}"
            )
        return {**result, "seconds": time.perf_counter() - started}


_DISTRIBUTED_ENVIRONMENT = frozenset(
    {
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "GROUP_WORLD_SIZE",
        "ROLE_RANK",
        "ROLE_NAME",
        "ROLE_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
    }
)
"""The variables that make a process a rank of a process group: those torch elastic gives
each worker of a launch (torch 2.13 ``distributed/elastic/agent/server/
local_elastic_agent.py:415-431``, documented in ``distributed/run.py:209-241``), and those
TRL's vLLM colocate mode writes into the training process's own environment on any number of
processes (``RANK``, ``LOCAL_RANK``, ``WORLD_SIZE``, then ``MASTER_ADDR`` and ``MASTER_PORT``
through ``ensure_master_addr_port``; TRL 1.14.2 ``generation/vllm_generation.py:330-335``,
``trainer/utils.py:98-116``), so a measurement after a colocate GRPO run would otherwise
start with that run's rendezvous."""

_DISTRIBUTED_PREFIXES = ("TORCHELASTIC_", "ACCELERATE_", "FSDP_")
"""Torch elastic's own and ``accelerate launch``'s (its config, as ``ACCELERATE_*`` and
``FSDP_*``; accelerate 1.14.0 ``utils/launch.py:86-96,175,284,305-326``): the launch's
settings, not the measurement's."""


def _scoring_numerics(
    recipe: ApplianceRecipe, reference: Reference | None = None
) -> tuple[str, str | None]:
    """The device and dtype the untouched and the trained model are both scored in, so the
    no-regression gate never compares two numerics.

    The evaluation profile's when the recipe declares a whole one (``evaluation:
    {batch_size: N}`` alone keeps the run's own). Otherwise, given the ``reference``, the
    numerics it recorded off the untouched model as scored: the trained model's export is
    loaded at them, the one scoring path for both (a full-weight run trains in float32, TRL's
    own default, and writes its export in float32; the untouched model is the
    checkpoint's own). Before the reference exists (its cache key, the untouched model's
    load): the training device and the resolved device lane's dtype
    (``recipe.trainer_settings.dtype``, ``training:`` or ``sft:``); on MPS with none declared
    float32, the MPS lane's numerics, the one precision that reproduces there (the
    mlx engine's measurements too, which takes no
    dtype lane), so a neutral Mac run cannot block on noise; else ``None``, the checkpoint's
    own.
    """
    profile = recipe.evaluation
    if profile is not None and not profile.batch_only:
        return profile.device, profile.dtype
    if reference is not None:
        return reference.device, reference.dtype
    from actuator.adapters.trl.appliance import appliance_device

    device = appliance_device(recipe)
    dtype = recipe.trainer_settings.dtype
    return device, ("float32" if dtype is None and device == "mps" else dtype)


# ---------------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------------


WARM_FRACTION = 0.25
"""How much of the budget the WARM window takes. Drift is not damage early in a
run, so the WARM window is mandatory."""

REACHABILITY_EPS = 1e-12

def calibrate(
    recipe: ApplianceRecipe,
    compiled: CompiledRecipe,
    reference: Reference,
    run_dir: Path,
) -> tuple[CompiledRecipe, dict[str, Any]]:
    """The flow's bounded calibration: SETPOINT_CAL plus plant identification.

    Setpoints are objects, resolved exactly once by the runtime.
    The contract loader refuses a ``relative`` setpoint outright
    (``actuator.contract.loader._setpoint``) so the resolution cannot happen anywhere
    by accident;
    this is the one place it happens, and it happens by **re-compiling** the same
    document with the measurement attached rather than by mutating an assembled
    object. A resolved setpoint that could still be edited would let the target
    move during the run, away from the measurement it was resolved from.

    **The reference is the PV's own measured range, not the probe score.** This is
    the point that matters most in this function: resolving the drift target as
    ``score_fraction * (1 + alpha)`` would be wrong. A
    probe-score fraction and a hidden-state MSE are different quantities in
    different units, and mapping one onto the other is only licensed by a
    *qualified* sensor (one that passed the correlation gate), and this tree ships
    no qualification of ``probe/drift`` for any model. On a fixture whose reference
    score is 0.0 the error would also be invisible in the arithmetic: it produces
    ``target = 0.0``, a
    perfectly plausible-looking drift setpoint that comes from nowhere.

    A declared operator gain is an override and pays no identification cost. A
    gain-less PI loop instead runs two isolated AHC graphs against fresh trainers:
    first bounded PRBS measures a response range; then the same deterministic
    PRBS schedule feeds the shipped RLS -> FOPDT -> SIMC tuner. The tuner and its
    synthetic PI target are shadowed, so ``set_gains`` remains a recorded
    counterfactual. Only the pass's last check may cross back into the compiler,
    and only as an AUTHORIZE-tier record (K-SNR and actuator-authority tests both
    passed, and the replay backtest where the gate ran one): a model an earlier
    check passed and a later one refuses is not promoted
    (:func:`_authorized_identification`). This is a compiler input,
    never a mutation of the live controller graph.

    If a relative setpoint is also pending, the untouched pre-excitation half of
    the first pass supplies its WARM samples. A flat WARM range leaves that
    setpoint unresolved, independently of a successful plant model. Conversely,
    an absolute setpoint needs no SETPOINT_CAL and a successful model can be
    promoted without inventing a second reachability requirement.
    """
    calibrated, calibration, _inputs = _calibrate(recipe, compiled, reference, run_dir)
    return calibrated, calibration


def _calibrate(
    recipe: ApplianceRecipe,
    compiled: CompiledRecipe,
    reference: Reference,
    run_dir: Path,
) -> tuple[CompiledRecipe, dict[str, Any], dict[str, Any]]:
    """:func:`calibrate`, and what it compiled the recipe with: ``{"setpoints": ...,
    "identified_gains": ...}``, the two inputs of :func:`compile_recipe` (empty when it compiled
    nothing anew), which :data:`TRAINED_FILE` carries so that :func:`after_training` compiles the
    same recipe."""
    scores = {name: score.fraction for name, score in reference.scores.items()}
    if not compiled.unresolved and not compiled.ungained:
        return compiled, {
            "probe_scores": scores,
            "resolved": {},
            "pv_range": {},
            "plant_id": {},
            "audit_paths": [],
            "note": (
                "no relative setpoint or unidentified gain was declared; "
                "nothing needed resolving"
            ),
        }, {"setpoints": {}, "identified_gains": {}}

    warm_steps = max(2, int(recipe.budget.steps * WARM_FRACTION))
    # The first half remains the full mandatory WARM window. PRBS is an
    # additional equally bounded half, not a relabelling that quietly cuts WARM
    # from 25% of the declared budget to 12.5%.
    identification_steps = 2 * warm_steps
    identified: dict[str, dict[str, float]] = {}
    plant_id: dict[str, Any] = {}
    audit_paths: list[str] = []
    samples: dict[str, list[float]] | None = None

    for index, cid in enumerate(compiled.ungained):
        result = _identify_controller(
            recipe,
            compiled,
            run_dir,
            cid,
            steps=identification_steps,
            index=index,
        )
        identified[cid] = {
            "k_p": float(result["gains"]["k_p"]),
            "k_i": float(result["gains"]["k_i"]),
        }
        plant_id[cid] = {
            "gains": dict(result["gains"]),
            "gate": dict(result["gate"]),
            "fopdt": dict(result["fopdt"]),
            "pv_range": dict(result["pv_range"]),
        }
        audit_paths.extend(str(p) for p in result["audits"])
        if samples is None:
            # Every identification pass begins with the knob at its declared
            # lower bound. One untouched pass supplies SETPOINT_CAL; later loops
            # start from fresh trainers and are evidence for their own knobs only.
            samples = {
                wire: list(series)
                for wire, series in dict(result["warm_samples"]).items()
            }

    if samples is None:
        samples = _warm_measure(recipe, compiled, run_dir, steps=warm_steps)

    if compiled.unresolved:
        pv_reference, ranges, unreachable = _pv_references(compiled, samples)
    else:
        # Plant authority was already checked by the gate above. An absolute
        # setpoint has no SETPOINT_CAL consumer, so re-running the relative-target
        # reachability rule here would manufacture a blocker for an unrelated path.
        pv_reference, ranges, unreachable = {}, {}, []
    # The measured range is NOT written to its own file: nothing would read it (its
    # one possible consumer, `envelope_breach`'s band, is refused at compile), and a
    # file outside RUN_ARTIFACTS is one `claim_run_dir` cannot see, so a second run
    # would overwrite it silently -- the narrow shape of the very defect that
    # function exists to prevent. The range reaches the receipt through
    # `calibration["pv_range"]`, which is hashed with the rest of the document.

    if unreachable:
        gained = (
            compile_recipe(recipe, identified_gains=identified)
            if identified
            else compiled
        )
        return gained, {
            "probe_scores": scores,
            "resolved": {},
            "pv_range": ranges,
            "warm_steps": warm_steps,
            "identification_steps": identification_steps if compiled.ungained else 0,
            "plant_id": plant_id,
            "audit_paths": audit_paths,
            "note": (
                f"NOT RESOLVED — the fast PV did not move during a {warm_steps}-step "
                f"WARM window for {unreachable}. Reachability is enforced: a "
                f"setpoint inside a range with no width is a number, not a target. "
                f"The controller keeps its placeholder and steers nothing; declare "
                f"the target in the sensor's own units to override."
            ),
        }, {"setpoints": {}, "identified_gains": identified}

    resolved = compile_recipe(
        recipe,
        calibration=pv_reference,
        identified_gains=identified,
    )
    targets = {
        cid: dict((controller_block(resolved.config, cid) or {}).get("setpoint", {}))
        for cid in compiled.unresolved
    }
    return resolved, {
        "probe_scores": scores,
        "resolved": targets,
        "pv_range": ranges,
        "warm_steps": warm_steps,
        "identification_steps": identification_steps if compiled.ungained else 0,
        "plant_id": plant_id,
        "audit_paths": audit_paths,
        "note": (
            (
                f"relative setpoints resolved once, against the fast PV's "
                f"own range measured over a {warm_steps}-step WARM window with every "
                f"controller shadowed — NOT against the probe score, which is a "
                f"different quantity in different units"
            )
            if compiled.unresolved
            else "no relative setpoint needed SETPOINT_CAL"
        )
        + (
            f"; gains for {sorted(identified)} were promoted only after bounded "
            f"PRBS -> RLS -> SIMC passed the AUTHORIZE plant-ID gate"
            if identified
            else ""
        ),
    }, {"setpoints": pv_reference, "identified_gains": identified}


CALIBRATION_EXCITATION_FRACTION = 0.5
"""The latter half of a calibration pass is PRBS; the first half observes u=0."""


def _calibration_config(
    compiled: CompiledRecipe,
    cid: str,
    *,
    steps: int,
    gate_endpoints: Mapping[str, float] | None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """One controller's isolated AHC calibration graph.

    The range pass has one live writer: bounded PRBS. The identification pass
    adds a shadow tuner and a shadow synthetic PI target. Their gain effect is
    therefore recorded with applied=False; calibrate promotes those numbers
    only after reading an AUTHORIZE-pass record. The target owns the real knob in
    the one-step observe phase solely to keep AHC ownership total and
    phase-scoped; it never applies a plant write.
    """
    if steps < 2:
        raise CompileError("calibration needs at least two optimizer steps")
    block = controller_block(compiled.config, cid)
    spec = compiled.recipe.controllers.get(cid)
    if block is None or spec is None:
        raise CompileError(
            f"controllers.{cid}.gains: no compiled PI loop exists for calibration"
        )
    measurement = str(block.get("measurement", ""))
    if not measurement.startswith("signal:"):
        raise CompileError(
            f"controllers.{cid}: plant identification needs a declared signal input"
        )
    knob_name = spec.knob
    knob = deep_copy_config(compiled.config["knobs"][knob_name])
    lo, hi = float(knob["min"]), float(knob["max"])
    ids = {
        "exciter": "__calibration_prbs",
        "tuner": "__calibration_tuner",
        "target": "__calibration_pi",
    }
    excitation_steps = max(1, steps // 2)
    hold = max(1, excitation_steps // 4)
    exciter: dict[str, Any] = {
        "kind": "exciter",
        "mode": "active",
        "knob": knob_name,
        "level_lo": lo,
        "level_hi": hi,
        "min_hold_steps": hold,
        "max_hold_steps": hold,
        "seed": compiled.recipe.run.seed,
        "window_end_step": steps,
        "window_frac": CALIBRATION_EXCITATION_FRACTION,
        "idle_level": lo,
        "subscribe": {"cadence": "1step"},
    }
    knob["writers"] = [{"controller": ids["exciter"]}]
    config: dict[str, Any] = {
        "run": {
            "id": f"{compiled.recipe.run.id}-calibration-{cid}",
            "seed": compiled.recipe.run.seed,
        },
        "budget": {"total_optimizer_steps": steps},
        "non_finite": deep_copy_config(compiled.config.get("non_finite", {})),
        "signals": deep_copy_config(compiled.config["signals"]),
        "knobs": {knob_name: knob},
        "controllers": {ids["exciter"]: exciter},
    }
    if gate_endpoints is None:
        return config, ids

    calibration_end = steps - 1
    config["phases"] = {
        "mode": "end_fraction",
        "spec": [
            ["calibrate", calibration_end / steps],
            ["observe", 1.0],
        ],
    }
    exciter["phases"] = ["calibrate"]
    exciter["window_end_step"] = calibration_end
    knob["writers"] = [
        {"controller": ids["exciter"], "phases": ["calibrate"]},
        {"controller": ids["target"], "phases": ["observe"]},
    ]
    config["controllers"][ids["target"]] = {
        "kind": "pi",
        "mode": "shadow",
        "phases": ["observe"],
        "measurement": measurement,
        "knob": knob_name,
        "k_p": 0.0,
        "k_i": 0.0,
        "bounds": [lo, hi],
        "slew": float(block.get("slew", (hi - lo) / 20.0)),
        "action": str(block.get("action", "direct")),
        "setpoint": {"kind": "absolute", "value": 0.0},
        "subscribe": {"cadence": "1step"},
    }
    config["controllers"][ids["tuner"]] = {
        "kind": "tuner",
        "mode": "shadow",
        "phases": ["calibrate"],
        "measurement": measurement,
        "knob": knob_name,
        "targets": [ids["target"]],
        "retune_every": 1,
        "warmup_updates": max(
            2,
            int((1.0 - CALIBRATION_EXCITATION_FRACTION) * calibration_end),
        ),
        "gate": {
            "pv_hi": float(gate_endpoints["pv_hi"]),
            "pv_lo": float(gate_endpoints["pv_lo"]),
            "u_max": hi,
        },
        "subscribe": {"cadence": "1step"},
    }
    # The bound the replay check certifies the identified gains against: the declared one, else
    # on an active loop the one its pinned qualification run wrote (refuse_before_spending
    # refuses an active loop with neither).
    tolerance = spec.model_tolerance
    if tolerance is None and spec.mode == "active":
        tolerance = _qualification_tolerance(compiled, cid)[0]
    if tolerance is not None:
        config["controllers"][ids["tuner"]]["backtest_tolerance"] = float(tolerance)
    config["plant_id_gate"] = {"tier": "authorize"}
    return config, ids


def _run_calibration_pass(
    recipe: ApplianceRecipe,
    compiled: CompiledRecipe,
    config: Mapping[str, Any],
    run_dir: Path,
    *,
    steps: int,
    audit_path: Path,
    run_key: str,
) -> tuple[dict[str, list[float]], list[Any]]:
    """Execute one calibration graph through the ordinary TRL AHC attachment. The trainer's
    scratch folder is removed however the pass ends (``appliance.discard_scratch``)."""
    from actuator.adapters.trl import attach
    from actuator.adapters.trl.appliance import build_trainer, discard_scratch, sampling_callback

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    trainer, _tokenizer = build_trainer(recipe, compiled, steps=steps)
    try:
        samples: dict[str, list[float]] = {wire: [] for wire in compiled.sensors}
        run = attach(
            trainer,
            config,
            signals=_host_signals(trainer, compiled, config, run_dir=run_dir),
            schedules=_host_schedules(trainer),
            audit_path=audit_path,
            grad_clip=recipe.transform.grad_clip,
            run_key=run_key,
        )
        trainer.add_callback(sampling_callback(run.host, samples))
        try:
            run.train()
            records = list(run.session.audit.records())
        finally:
            run.close()
    finally:
        discard_scratch(trainer)
    return samples, records


def _authorized_identification(
    records: Sequence[Any],
    *,
    cid: str,
    tuner_id: str,
    target_id: str,
) -> tuple[dict[str, float], dict[str, Any], dict[str, Any]]:
    """The shadow gain effect of the pass's last check, with its gate and plant model, where that
    check passed AUTHORIZE. Each tick the tuner runs re-identifies the plant from every transition
    recorded so far, so a later check has seen data an earlier one was not estimated on, and the
    last decides: a model kept only while it holds on new data, as system identification validates
    a model on data other than its estimation data. A model that passed earlier and that a later
    check refuses is not promoted."""
    authorized: tuple[dict[str, float], dict[str, Any], dict[str, Any]] | None = None
    last_internal: dict[str, Any] = {}
    passed_at = last_at = None  # the steps of the last check that passed, and of the last check
    for record in records:
        if getattr(record, "controller_id", None) != tuner_id:
            continue
        internal = dict(getattr(record, "internal", {}))
        last_internal, last_at, authorized = internal, getattr(record, "step_decided", None), None
        gate = dict(internal.get("gate", {}))
        if internal.get("tier") != "authorize":
            continue
        if not (
            gate.get("valid")
            and gate.get("snr_passes")
            and gate.get("authority_passes")
        ):
            continue
        if "backtest_passes" in gate and not gate.get("backtest_passes"):
            continue
        for effect in getattr(record, "effects", ()):
            row = dict(effect)
            if row.get("effect") != "set_gains" or row.get("target") != target_id:
                continue
            if row.get("applied"):
                raise FlowError(
                    f"controllers.{cid}: calibration tuner applied its gain effect "
                    f"while declared shadow; refusing provenance from a broken ladder"
                )
            proposed = dict(dict(row.get("detail", {})).get("would_be", {}))
            if "k_p" in proposed and "k_i" in proposed:
                authorized = (
                    {"k_p": float(proposed["k_p"]), "k_i": float(proposed["k_i"])},
                    gate,
                    dict(internal.get("fopdt", {})),
                )
                passed_at = last_at
    if authorized is not None:
        return authorized
    gate = dict(last_internal.get("gate", {}))
    raise CompileError(
        f"controllers.{cid}.gains: PRBS/RLS produced no AUTHORIZE-tier plant model"
        + (
            f" by the end of its pass (the check at step {passed_at} passed, the last, at step "
            f"{last_at}, did not, and the last decides)"
            if passed_at is not None
            else ""
        )
        + f"; no gain was promoted (the last check: K_snr={gate.get('K_snr')}, "
        f"snr_passes={gate.get('snr_passes')}, "
        f"authority_passes={gate.get('authority_passes')}, "
        f"replay backtest={gate.get('backtest_passes', 'not required')}, "
        f"reason={gate.get('reason', 'insufficient identified evidence')}). "
        f"The calibration audit was retained. Declare operator gains only if you "
        f"intend to override this refusal."
    )


def _identify_controller(
    recipe: ApplianceRecipe,
    compiled: CompiledRecipe,
    run_dir: Path,
    cid: str,
    *,
    steps: int,
    index: int,
) -> dict[str, Any]:
    """Measure one SISO response, then identify it in an isolated repeat."""
    calibration_dir = run_dir / "calibration"
    range_audit = calibration_dir / f"{index:03d}-range.jsonl"
    ident_audit = calibration_dir / f"{index:03d}-identify.jsonl"

    range_config, ids = _calibration_config(
        compiled, cid, steps=steps, gate_endpoints=None
    )
    samples, _range_records = _run_calibration_pass(
        recipe,
        compiled,
        range_config,
        run_dir,
        steps=steps,
        audit_path=range_audit,
        run_key=f"{recipe.run.id}-calibration-{index}-range",
    )
    block = controller_block(compiled.config, cid) or {}
    wire = str(block["measurement"]).split(":", 1)[1]
    series = [float(v) for v in samples.get(wire, ()) if math.isfinite(float(v))]
    window_start = int((1.0 - CALIBRATION_EXCITATION_FRACTION) * steps)
    warm_samples = {
        name: list(values[:window_start]) for name, values in samples.items()
    }
    excited = series[window_start:]
    if len(excited) < 2 or max(excited) - min(excited) <= REACHABILITY_EPS:
        raise CompileError(
            f"controllers.{cid}.gains: bounded PRBS did not produce a measurable "
            f"response on {wire!r} over {steps} calibration steps "
            f"(usable excited samples={len(excited)}). The AUTHORIZE gate therefore "
            f"fails closed and no gain was promoted. The calibration audit was retained."
        )
    # The AUTHORIZE authority test consumes only |pv_hi - pv_lo|, while K-SNR
    # separately carries estimator uncertainty. Use the observed excited span
    # without claiming that these are steady-state readings at either PRBS level.
    endpoints = {"pv_hi": max(excited), "pv_lo": min(excited)}

    identify_config, ids = _calibration_config(
        compiled,
        cid,
        steps=steps,
        gate_endpoints=endpoints,
    )
    _samples, records = _run_calibration_pass(
        recipe,
        compiled,
        identify_config,
        run_dir,
        steps=steps,
        audit_path=ident_audit,
        run_key=f"{recipe.run.id}-calibration-{index}-identify",
    )
    gains, gate, fopdt = _authorized_identification(
        records,
        cid=cid,
        tuner_id=ids["tuner"],
        target_id=ids["target"],
    )
    return {
        "controller": cid,
        "gains": gains,
        "gate": gate,
        "fopdt": fopdt,
        "pv_range": {"lo": endpoints["pv_lo"], "hi": endpoints["pv_hi"]},
        "warm_samples": warm_samples,
        "audits": [
            str(range_audit.relative_to(run_dir)),
            str(ident_audit.relative_to(run_dir)),
        ],
    }


def _warm_measure(
    recipe: ApplianceRecipe, compiled: CompiledRecipe, run_dir: Path, *, steps: int
) -> dict[str, list[float]]:
    """Run the plant with nothing steering it, and record what the fast PV does. The trainer's
    scratch folder is removed however the window ends (``appliance.discard_scratch``)."""
    from actuator.adapters.trl import attach
    from actuator.adapters.trl.appliance import build_trainer, discard_scratch, sampling_callback

    shadowed = _shadowed(compiled.config, steps)
    trainer, _tokenizer = build_trainer(
        recipe,
        compiled,
        steps=steps,
        anchor_lambda_override=0.0,
        distill_weight_override=0.0,
    )
    try:
        samples: dict[str, list[float]] = {wire: [] for wire in compiled.sensors}
        # No unlink. `claim_run_dir` refused this directory if it already held one of
        # these, so there is nothing here to remove -- and removing it by name would let a
        # second run destroy the first one's record.
        audit = run_dir / "warm.jsonl"
        run = attach(
            trainer,
            shadowed,
            signals=_host_signals(trainer, compiled, shadowed, run_dir=run_dir),
            schedules=_host_schedules(trainer),
            audit_path=audit,
            grad_clip=recipe.transform.grad_clip,
            run_key=f"{recipe.run.id}-warm",
        )
        # AFTER attach, and reading the host rather than the trainer: the sampler
        # takes its readings from `host.signal_fns`, which is the map `attach` just
        # assembled from the recipe's own declaration and the one the controllers
        # read. One producer table, two consumers.
        trainer.add_callback(sampling_callback(run.host, samples))
        try:
            run.train()
        finally:
            run.close()
    finally:
        discard_scratch(trainer)
    return samples


def _shadowed(config: Mapping[str, Any], steps: int) -> dict[str, Any]:
    """The same control system, with nothing allowed to act. WARM observes."""
    import copy

    out = copy.deepcopy(dict(config))
    out["run"] = {**dict(out.get("run", {})), "id": f"{out['run']['id']}-warm"}
    out["budget"] = {**dict(out["budget"]), "total_optimizer_steps": steps}
    for block in out.get("controllers", {}).values():
        block["mode"] = "shadow"
    # WARM measures the no-anchoring plant, exactly u=0. The steered run may have
    # declared a positive lower bound, so its physical KnobSpec cannot honestly
    # describe this separate reference-measurement trainer. Widen only the copied
    # WARM spec to include zero and make zero its declared/read-back default. The
    # original operator envelope is untouched, and every WARM controller is
    # shadowed, so this temporary representation authorizes no out-of-envelope
    # steered write.
    anchor = dict(out.get("knobs", {}).get("anchor.lambda") or {})
    if anchor:
        anchor["min"] = min(0.0, float(anchor["min"]))
        anchor["max"] = max(0.0, float(anchor["max"]))
        anchor["default"] = 0.0
        out["knobs"]["anchor.lambda"] = anchor
    distill = dict(out.get("knobs", {}).get("distill.weight") or {})
    if distill:
        distill["min"] = min(0.0, float(distill["min"]))
        distill["max"] = max(0.0, float(distill["max"]))
        distill["default"] = 0.0
        out["knobs"]["distill.weight"] = distill
    return out


def _pv_references(
    compiled: CompiledRecipe, samples: Mapping[str, Sequence[float]]
) -> tuple[dict[str, float], dict[str, Any], list[str]]:
    """Turn WARM samples into one reference per probe, refusing flat ranges.

    **The first sample is dropped, and that is the reachability claim's teeth.**
    At step 0 the policy *is* the reference the drift sensor was snapshotted from,
    so ``last_drift`` is zero by construction — it is a fact about the
    measurement's origin, not an excursion the plant produced. Keeping it would
    make ``lo = 0.0`` on every run, so ``(hi - lo) > eps`` would pass on a PV that
    had not moved under anything, and *"reachability is enforced, not assumed"*
    would be weaker than it reads. Dropping the
    start-up transient makes the range one the plant actually traversed, and a
    window that produces fewer than two usable samples afterwards is reported
    unreachable rather than resolved from one point.
    """
    references: dict[str, float] = {}
    ranges: dict[str, Any] = {}
    unreachable: list[str] = []
    for entry in compiled.recipe.preserve:
        if entry.sensor is None:
            continue
        wire = _wire_for_sensor(compiled, entry.sensor)
        finite = [v for v in samples.get(wire, ()) if math.isfinite(v)]
        values = finite[1:]
        lo, hi = (min(values), max(values)) if values else (0.0, 0.0)
        ranges[entry.probe] = {
            "wire": wire,
            "lo": lo,
            "hi": hi,
            "n": len(values),
            "dropped_startup_samples": len(finite) - len(values),
        }
        if len(values) < 2 or (hi - lo) <= REACHABILITY_EPS:
            unreachable.append(entry.probe)
            continue
        # The reference is the top of the measured unsteered range: the setpoint
        # then reads as "hold the PV no worse than what happens with nobody
        # steering, plus the declared tolerance", which is a statement about this
        # plant rather than a number transferred from somewhere else.
        references[entry.probe] = hi
    return references, ranges, unreachable


# ---------------------------------------------------------------------------
# steer + guard
# ---------------------------------------------------------------------------


def steer_and_guard(
    recipe: ApplianceRecipe,
    compiled: CompiledRecipe,
    packs: Mapping[str, ProbePack],
    run_dir: Path | None,
    *,
    qualify_every: int | None = None,
) -> tuple[
    dict[str, Any] | None, str | None, Any, dict[str, Any], Any, dict[str, Any] | None, float | None
]:
    """The training run, up to and including the scored export. Returns ``(contract receipt,
    audit path, trainer, training, staged, merge, exported)``: ``training`` what the trainer ran
    with, read back as it finished, ``staged`` the :class:`~actuator.actuators.export.ExportArtifact`
    of the trained model's bytes written for the final measurement (:data:`SCORED_EXPORT`),
    which :func:`after_training` makes once this process has exited (:data:`TRAINING_STAGE_ENV`),
    and ``exported`` the seconds that export took (the gather, the adapter, the merge, the
    write and the hash; ``None`` on the mlx engine, whose fuse is its training's), which
    :func:`_train` records as a stage of its own so the training's time is the training's
    (the training stage compares like for like, the gate's work beside it).

    A LoRA run under FSDP2 or on a 4-bit base (``quantization:``, or a checkpoint stored in
    bitsandbytes 4-bit, which loads in 4 bits from its own config) writes its adapter alone
    (:data:`ADAPTER_DIR`; under FSDP2 gathered with no whole model, ``appliance.gather_adapter``)
    and no scored export: ``staged`` is ``None`` and ``merge`` is what the merge reads off the
    trained model (``methods.trained_config``), for :func:`after_training` to merge once this
    process and its ranks have exited (``methods.merged_export``, in a process of its own), with
    the base on the run's GPUs first and the remainder in this computer's memory. So that final
    export does not gather the whole model into host memory, nor does a 4-bit run's merge
    reload it whole there; four loads do: FSDP2's own load of an unquantized base, a zeroed
    copy on every process but the first (TRL's ``fsdp2.yaml``, ``fsdp_cpu_ram_efficient_loading``;
    transformers 5.15.1 ``modeling_utils.py:4744-4751``), each checkpoint a
    LoRA run under FSDP2 saves
    (``training.select_best``, ``training.save_steps``; ``Trainer.save_model``'s whole gather,
    transformers 5.15.1 ``trainer.py:3093``, ``:3815-3818``), ``--fsdp-offload`` (torch's
    ``CPUOffloadPolicy`` keeps every rank's shard there while it trains), and a merge base with a
    cloned chat template whose placement spills past the GPUs (``measure._spread``). ``merge`` is
    ``None`` otherwise.

    The trainer is built with the run directory (``build_trainer(..., run_dir=)``, where its
    checkpoints, stop file and completions go) and trained with what resumes it
    (``appliance.train_kwargs``: a checkpoint to resume from, which transformers reads only as
    an argument of ``train()``, ``training_args.py:744-747``).

    On the writer rank a ``ProgressCallback`` writes the live progress to
    :data:`PROGRESS_FILE`. ``training.engine: mlx`` builds no trainer: mlx-lm trains and
    fuses (:func:`_train_on_mlx`) and the trainer comes back ``None``.

    With control omitted (:attr:`CompiledRecipe.control_omitted`) the
    trainer ``build_trainer`` returns is trained as it stands, with no AHC session,
    no callback and no audit log, and the contract receipt and audit path are
    ``None``; the export and the trainer come back as for a controlled run.

    The trained model is written once for its final measurement; the export promotes those
    bytes. Nothing here releases the trainer's models: the process exits after the training
    stage, and that gives the device back (:data:`TRAINING_STAGE_ENV`).

    ``qualify_every`` turns on the **qualification-sampling producer**, the
    in-product path by which the qualification gate can be passed (without it the
    gate would be a lock with no key-cutting machine). Every ``qualify_every``
    optimizer steps the run samples the pair the gate needs: the fast PV, read off
    the host's own ``signal_fns`` (the map the controllers read), and the slow
    ground truth, measured by the same greedy pack scoring the reference and final
    stages use.
    The pairs land in :data:`QUALIFICATION_SAMPLES_FILE` beside the audit log,
    bound to this run's plant. Opt-in, because each sample costs a real probe
    generation mid-run; ``None`` (the default) changes nothing about the run.

    ``run_dir`` is ``None`` on every rank but the writer of a multi-process launch: that
    rank trains its share of the plant and writes nothing (no audit log, no contract
    receipt, no export), and its ``staged`` comes back ``None``.

    The trainer's scratch folder is removed however the training ends, finished, refused,
    failed or stopped (``appliance.discard_scratch``), and only after the scored export, its
    last reader (the checkpoint ``training.select_best`` loads at the end of ``train()``, the
    model or adapter a sharded run saves there, ``appliance.saved_dir``).
    """
    if _engine(recipe) == "mlx":
        return _train_on_mlx(recipe, run_dir)
    pairs = _qualification_pairs(recipe, compiled) if qualify_every else []

    from actuator.adapters.trl.appliance import build_trainer, discard_scratch

    trainer, tokenizer = build_trainer(recipe, compiled, run_dir=run_dir)
    try:
        return _steered(recipe, compiled, packs, run_dir, trainer, tokenizer, pairs, qualify_every)
    finally:
        discard_scratch(trainer)


def _steered(
    recipe: ApplianceRecipe,
    compiled: CompiledRecipe,
    packs: Mapping[str, ProbePack],
    run_dir: Path | None,
    trainer: Any,
    tokenizer: Any,
    pairs: list[tuple[str, str, str]],
    qualify_every: int | None,
) -> tuple[
    dict[str, Any] | None, str | None, Any, dict[str, Any], Any, dict[str, Any] | None, float | None
]:
    """:func:`steer_and_guard` on the trainer it built: the training run and the scored export."""
    from actuator.adapters.trl.appliance import (
        gather_adapter,
        gather_sharded,
        launch_read_back,
        saved_dir,
    )
    from actuator.adapters.trl.methods import drop_page_cache, merge_lora, trained_config
    from actuator.adapters.trl.readback import read_back

    if run_dir is not None:  # the writer's live progress; ProgressCallback is TRL's on_log
        from actuator.adapters.trl.progress import ProgressCallback

        trainer.add_callback(ProgressCallback(run_dir / PROGRESS_FILE))
    # Mid-run scoring takes a whole profile; `evaluation: {batch_size: N}` alone is the
    # gate's batch, and mid-run scoring keeps the run's own (appliance.run_profile).
    profile = recipe.evaluation
    if profile is not None and profile.batch_only:
        profile = None
    options = {"profile": profile} if profile is not None else {}
    if recipe.probe_scores is not None:  # on either path
        from actuator.adapters.trl.appliance import probe_score_callback

        items = recipe.probe_scores.items or {
            entry.probe: range(len(packs[entry.probe].prompts))
            for entry in recipe.preserve
            if is_pack(entry.probe)  # mid-run scores are packs' (heldout, lm-eval: the ends)
        }
        trainer.add_callback(
            probe_score_callback(
                trainer, tokenizer, packs, items, every=recipe.probe_scores.every,
                path=None if run_dir is None else run_dir / PROBE_SCORES_FILE, **options,
            )
        )

    def finish() -> tuple[dict[str, Any], Any, dict[str, Any] | None, float]:
        # What the trainer ran with is read before anything touches the model; then
        # one model is written for scoring and export: a LoRA adapter merged into its
        # weights (a merge taken after scoring would export other numbers than those scored:
        # the base and adapter products summed round differently from one merged matrix, and
        # near-tied logits turn that rounding into different greedy completions).
        training = {**read_back(trainer, recipe.transform.kind), **launch_read_back(trainer)}
        # The boundary `_training_stage` records between the training and the writing of the
        # trained model (`exported`, from here): the writer's rows of both phases.
        _phase(run_dir, "train", "done")
        _phase(run_dir, "save", "started")
        started = time.perf_counter()
        merge = None  # what after_training merges once this stage has exited
        if trainer.is_fsdp_enabled and recipe.lora is not None:
            # The adapter alone, gathered by every rank and written by the writer into
            # appliance.saved_dir (never the checkpoints folder training.save_steps keeps); the
            # base stays sharded, and after_training merges it in a process of its own.
            gather_adapter(trainer, writer=run_dir is not None)
            model = None
            if run_dir is not None:
                _keep_adapter(saved_dir(trainer), run_dir / ADAPTER_DIR, tokenizer)
                merge = trained_config(trainer.model)
        elif trainer.is_fsdp_enabled:
            # A full fine-tune's weights are sharded across the ranks: every rank takes part in
            # the gather, and the writer gets the whole model back on its CPU.
            model = gather_sharded(trainer, recipe, writer=run_dir is not None)
        elif run_dir is None:
            model = None
        else:
            # accelerate wraps `forward` in its training autocast (bf16 on the CPU, outputs
            # cast to fp32); the exported artifact runs without it, so the scored model does.
            model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
            if recipe.lora is not None:
                # The adapter as trained, before the merge (`export --adapter` copies it).
                save_model_and_tokenizer((model, tokenizer), run_dir / ADAPTER_DIR)
                # A base held in 4 bits, declared or the checkpoint's own: transformers' 4-bit
                # quantizer marks the model it loads either way (is_loaded_in_4bit,
                # quantizer_bnb_4bit.py:146), which PEFT's wrappers pass through.
                held4 = recipe.quantization is not None or getattr(
                    model, "is_loaded_in_4bit", False
                )
                if not held4:  # merged on the GPU it trained on
                    trainer.optimizer.state.clear()  # read by nothing after training: room to merge
                    model = merge_lora(model)
                else:  # into the 16-bit base, once this stage has exited
                    merge = trained_config(model)
                    model = None
        if model is None:
            # Not the writer, or the adapter written for after_training to merge: this
            # rank's share, and the 4-bit model, go with its process.
            _phase(run_dir, "save", "done")
            return training, None, merge, time.perf_counter() - started
        # The gate scores the exact artifact: its bytes, written once in the
        # trained dtype, then loaded in a fresh process, once this one has exited
        # (after_training), by the function that scored the untouched model, which applies
        # the scoring dtype at load as it did for the original checkpoint. Not cast here: after a
        # full fine-tune a cast would build a second copy on the training device while the
        # optimizer's state is still there (a merged run's is released before its merge). The
        # training process keeps kernels the artifact never runs (Liger's module-wide patch, the
        # FlashAttention it trained with).
        from actuator.actuators.export import export_backend_native

        # The base's files were last read at the trainer's load: where they and the export would
        # not fit together in the memory reclaim acts on, their pages leave the page cache before
        # the write, as in the merge's process (methods.drop_page_cache); else they stay warm.
        drop_page_cache(recipe.model, recipe.model_args)
        staged = export_backend_native(
            (model, tokenizer), run_dir / SCORED_EXPORT, exporter=save_model_and_tokenizer
        )
        _phase(run_dir, "save", "done")
        return training, staged, None, time.perf_counter() - started

    if compiled.control_omitted:
        from actuator.adapters.trl.appliance import train_kwargs

        trainer.train(**train_kwargs(recipe))
        training, staged, merge, exported = finish()
        return None, None, trainer, training, staged, merge, exported

    from actuator.adapters.trl import attach, format_receipt

    # No unlink here: audit history is a tree, never rewritten.
    audit_path = None if run_dir is None else run_dir / "audit.jsonl"
    run = attach(
        trainer,
        compiled.config,
        # `attach` refuses a declared-but-unsupplied signal rather than letting it
        # reach controllers as an absent input (`attach._wire_signals`). The gradient-domain
        # signals it wires itself; `probe/drift` is produced inside `compute_loss`,
        # where the hidden states exist, so the trainer has to hand it over.
        signals=_host_signals(trainer, compiled, compiled.config, run_dir=run_dir),
        schedules=_host_schedules(trainer),
        audit_path=audit_path,
        # The recipe's own key, not a default this module chose. Without it
        # `spike_zscore` and `two_tier_restart` would be structurally unreachable:
        # they would validate clean and die in `attach` naming a Python argument the
        # operator has no way to supply.
        grad_clip=recipe.transform.grad_clip,
        run_key=f"{recipe.run.id}-appliance",
    )
    sampled: list[dict[str, Any]] = []
    if pairs:
        # The TrainerCallback transport lives in the adapter beside its sibling
        # sampling_callback — the recipes package imports no trainer stack.
        # Policy (pairs, cadence, artifact, refusals) stays here with the flow.
        from actuator.adapters.trl.appliance import qualification_sampling_callback

        trainer.add_callback(
            qualification_sampling_callback(
                run.host, trainer, tokenizer, packs, pairs,
                every=int(qualify_every or 1), rows=sampled,
                profile=profile,
            )
        )
    try:
        run.train()
        contract_receipt = None
        if run_dir is not None:
            contract_receipt = run.receipt()
            (run_dir / "contract-receipt.txt").write_text(format_receipt(run) + "\n")
        training, staged, merge, exported = finish()
    finally:
        run.close()
    if pairs and run_dir is not None:
        sampled_wires = {wire for wire, _probe, _registry in pairs}
        loops = {
            cid: str(block.get("measurement", "")).removeprefix("signal:")
            for cid in compiled.recipe.controllers
            if (block := controller_block(compiled.config, cid)) is not None
        }
        tolerances, unset = _model_tolerances(
            run_dir / "audit.jsonl",
            {cid: wire for cid, wire in loops.items() if wire in sampled_wires},
        )
        for line in unset:  # said, beside the run's output; the file holds no entry for them
            print(line, flush=True)
        write_qualification_samples(
            run_dir,
            model=recipe.model,
            run_id=recipe.run.id,
            backend=recipe.transform.backend,
            cadence_steps=int(qualify_every or 1),
            budget_steps=recipe.budget.steps,
            signals=_qualification_blocks(pairs, sampled),
            model_tolerance=tolerances,
        )
    return (
        contract_receipt,
        None if audit_path is None else str(audit_path),
        trainer,
        training,
        staged,
        merge,
        exported,
    )


def _engine(recipe: ApplianceRecipe) -> str:
    """``training.engine``: ``actuator``, ``trl`` (undeclared), ``unsloth`` or ``mlx``."""
    return recipe.trainer_settings.engine or "trl"


def _train_on_mlx(
    recipe: ApplianceRecipe, run_dir: Path | None
) -> tuple[None, None, None, dict[str, Any], Any, None, None]:
    """``training.engine: mlx``: mlx-lm trains and fuses the
    adapter into Hugging Face weights outside TRL
    (``actuator.adapters.mlx.train_to_artifact``), so no trainer, guardrail or controller
    attaches (the schema refuses them beside it). The fused weights are this run's staged
    export: measured after the training stage (:func:`after_training`) by the process and code
    path every engine's are, then promoted or kept by the gate exactly as a TRL run's
    :data:`SCORED_EXPORT` (``export_stage``)."""
    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.mlx import train_to_artifact

    if run_dir is None:  # pragma: no cover - mlx trains in one process, the writer
        raise FlowError("training.engine: mlx trains in one process. Nothing was trained.")
    artifact_dir, training = train_to_artifact(recipe, run_dir)
    staged = replace(inspect_artifact(artifact_dir), exporter="mlx_lm fuse")
    return None, None, None, dict(training), staged, None, None


def refuse_unavailable_engine(recipe: ApplianceRecipe) -> None:
    """The mlx engine's machine check, before anything is spent and beside the TRL engine's
    (``appliance.refuse_unavailable``): an Apple Silicon Mac with mlx-lm, and a model it can
    train (``actuator.adapters.mlx.mlx_unavailable(recipe)``, its own sentence). The launching
    process asks it with its other pre-spend checks, before the download and the reference
    measurement (``cli/launch.py``), and the training stage asks it again
    (:func:`_begin`). Run time only, not document validation, so ``actuator validate`` of an mlx
    recipe works off a Mac and downloads nothing."""
    if _engine(recipe) != "mlx":
        return
    from actuator.adapters.mlx import mlx_unavailable

    problem = mlx_unavailable(recipe)
    if problem is not None:
        raise FlowError(f"{problem} Nothing was run.")


def refuse_sampling_request(compiled: CompiledRecipe, qualify_every: int | None) -> None:
    """The ``--qualify-every`` refusals: the recipe and the flag decide them, so
    ``run_recipe`` calls this before the reference is measured."""
    if qualify_every is not None and qualify_every < 1:
        raise FlowError(
            f"qualify_every={qualify_every} is not a sampling cadence. Sampling "
            f"happens at most once per optimizer step, the only point where the "
            f"parameters change: two samples within one step would measure the same "
            f"parameters."
        )
    if qualify_every and (
        not _qualification_pairs(compiled.recipe, compiled) or compiled.control_omitted
    ):
        raise FlowError(
            "qualification sampling was requested, but no preserve entry declares "
            "a sensor read by a control system, so there is no (fast PV, slow "
            "ground truth) pair to sample. Declare `preserve[].sensor` for the "
            "property the sensor stands in for and a guardrail or controller, or "
            "drop the sampling request. Nothing was run."
        )


def _qualification_pairs(
    recipe: ApplianceRecipe, compiled: CompiledRecipe
) -> list[tuple[str, str, str]]:
    """``(wire, probe, sensor registry)`` for every preserve entry with a sensor.

    The pairing is the recipe's own declaration — the same wire lookup
    ``calibrate`` and ``_pv_references`` use — never a guess: the fast PV that
    stands in for a property is qualified against that property's probe and no
    other."""
    pairs: list[tuple[str, str, str]] = []
    for entry in recipe.preserve:
        if entry.sensor is None:
            continue
        pairs.append((_wire_for_sensor(compiled, entry.sensor), entry.probe, entry.sensor))
    return pairs


def _wire_for_sensor(compiled: CompiledRecipe, registry: str) -> str:
    """The wire a ``preserve[].sensor`` registry entry compiled to.

    One derivation, used by ``_pv_references`` and ``_qualification_pairs``,
    and **guarded**: a bare ``next(...)`` over a generator would raise
    ``StopIteration`` — not an :class:`ActuatorRefusal` — if the compiler and
    this lookup ever disagree. A ``StopIteration`` escaping a flow is an
    exception the CLI reports as *"INTERNAL ERROR"* with no statement of what
    went wrong, and inside a generator it can even be swallowed as a silent stop.

    ``compile_recipe`` matches every declared sensor against the backend
    capability table before this runs, so reaching the refusal means the
    compiler and this table disagree — a defect, and it says so, exactly as the
    ``_host_signals`` fallbacks do.
    """
    for wire, binding in compiled.sensors.items():
        if binding.registry == registry:
            return wire
    raise FlowError(  # pragma: no cover - compile_recipe refuses this first
        f"the preserve sensor {registry!r} compiled to no wire; the recipe "
        f"compiled with wires {sorted(compiled.sensors)}. compile_recipe should "
        f"have refused this against the backend capability table, so reaching "
        f"here means the compiler and this lookup disagree, which is a defect "
        f"in Actuator rather than a problem with the recipe."
    )


def _qualification_blocks(
    pairs: Sequence[tuple[str, str, str]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Rearrange sampled rows into the artifact's per-wire blocks."""
    def clean(value: float) -> float | None:
        # Strict JSON cannot carry NaN/Inf; a reading that did not happen is
        # null, and the gate masks it pairwise (never treats it as a number).
        return float(value) if math.isfinite(value) else None

    blocks: dict[str, dict[str, Any]] = {}
    for wire, probe, registry in pairs:
        blocks[wire] = {
            "sensor_registry": registry,
            "probe": probe,
            "steps": [int(r["step"]) for r in rows],
            "sensor": [clean(float(r["pv"].get(wire, float("nan")))) for r in rows],
            "target": [clean(float(r["truth"][probe])) for r in rows],
        }
    return blocks


def _model_tolerances(
    audit: Path, loops: Mapping[str, str]
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """``({controller id: {"value", "sigma_of_first_differences", "readings", "rule"}}, the
    sentences for the loops given none)``: each loop's ``model_tolerance`` by
    :data:`TOLERANCE_RULE`, from this run's own audit log, read by the contract's reader with its
    rollover parts (``contract.records.read_audit_log``), for ``loops`` (``{controller id: the
    wire of the sensor it reads}``). A log that is absent, cannot be read, or holds a line that
    does not parse gives no tolerance, since the readings could not be checked whole (the reader's
    own rule for a torn line), and each loop's sentence says so. Every tick of every loop is one
    decision record whose
    ``inputs`` hold each signal it read, under its wire's name, with its value and the step it was
    measured at (``contract/records.py`` ``RecordInput``); one reading per measured step is kept
    (a stale reading repeated on a later tick is the same measurement), non-finite ones are left
    out, and the standard deviation is the sample one (``statistics.stdev``), as
    :data:`TOLERANCE_RULE` says. A loop with fewer than three readings, or with
    no spread in their step-to-step changes, has no noise to bound: no tolerance is written for
    it, and its sentence says why. Never a verdict (rho, p): the gate recomputes that
    (:func:`write_qualification_samples`)."""
    import itertools
    import statistics

    from actuator.contract.records import audit_log_parts, read_audit_log

    readings: dict[str, dict[int, float]] = {wire: {} for wire in loops.values()}
    try:
        log = read_audit_log(audit)
        why = None if log.rows or audit_log_parts(audit) else f"there is no audit log at {audit}"
    except OSError as exc:
        why = f"its audit log {audit} could not be read ({exc.strerror or exc})"
    if why is None and log.malformed_lines:
        lines = ", ".join(str(n) for n in log.malformed_lines)
        why = f"its audit log {audit} holds lines that do not parse ({lines})"
    if why is not None:
        return {}, [f"controllers.{cid}: no model_tolerance written: {why}" for cid in loops]
    for row in log.rows:
        for item in row.get("inputs") or ():
            series = readings.get(item.get("name"))
            value = item.get("value")
            if (
                series is None
                or isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
            ):
                continue
            series[int(item["as_of_step"])] = float(value)
    tolerances: dict[str, dict[str, Any]] = {}
    unset: list[str] = []
    for cid, wire in sorted(loops.items()):
        series = [value for _step, value in sorted(readings[wire].items())]
        changes = [after - before for before, after in itertools.pairwise(series)]
        sigma = statistics.stdev(changes) if len(changes) >= 2 else 0.0
        if not sigma > 0:
            unset.append(
                f"controllers.{cid}: no model_tolerance written: this run recorded "
                f"{len(series)} finite readings of {wire}, and a tolerance needs at least three "
                f"whose step-to-step changes vary"
            )
            continue
        tolerances[cid] = {
            "value": 3 * sigma,
            "sigma_of_first_differences": sigma,
            "readings": len(series),
            "rule": TOLERANCE_RULE,
        }
    return tolerances, unset


def write_qualification_samples(
    run_dir: Path,
    *,
    model: str,
    run_id: str,
    backend: str,
    cadence_steps: int,
    budget_steps: int,
    signals: Mapping[str, Mapping[str, Any]],
    model_tolerance: Mapping[str, Mapping[str, Any]] | None = None,
) -> Path:
    """Write the qualification-samples artifact — samples, never a verdict.

    The file deliberately carries **no rho/p/n summary**: the qualification gate is
    recomputed by whoever consumes the samples (``validate_declared_
    qualification`` reads this file when ``qualification.samples`` names its
    path), so there is no summary to launder. What it must carry is the plant
    binding — these pairs are evidence about the model named here and no other —
    and the **pairing convention** the two series were
    sampled under (:data:`QUALIFICATION_ALIGNMENT`): a correlation between two
    series is a claim about how they were paired, so the claim travels with the
    numbers instead of living only in a callback's source.

    **Written atomically**: the bytes land in a sibling temporary
    file and are moved into place with :func:`os.replace`, which is atomic on
    POSIX and Windows for a same-directory rename. ``write_text`` truncates
    first, so an interrupted write would leave a half-written artifact under a name
    the next run's gate would read as evidence — and a truncated JSON document is
    an input the reading side must refuse. The receipt
    pins these bytes as an evidence bundle, so a partial file would also be
    hashed and reported as a record.

    ``model_tolerance``: each loop's tolerance by controller id (:func:`_model_tolerances`), a
    top-level field the gate does not read (``contract.qualify._samples_from_reference`` reads the
    schema, the plant and ``signals``), so the samples and their gate are unchanged by it.
    """
    from actuator.contract.qualify import SAMPLES_SCHEMA

    payload = json.dumps(
        {
            "schema": SAMPLES_SCHEMA,
            "plant": {"model": model, "run_id": run_id, "backend": backend},
            "cadence_steps": int(cadence_steps),
            "budget_steps": int(budget_steps),
            "alignment": QUALIFICATION_ALIGNMENT,
            "signals": {name: dict(block) for name, block in signals.items()},
            "model_tolerance": {cid: dict(entry) for cid, entry in (model_tolerance or {}).items()},
        },
        indent=1,
        sort_keys=True,
    )
    path = run_dir / QUALIFICATION_SAMPLES_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(payload + "\n")
    os.replace(tmp, path)
    return path


APPLIANCE_PRODUCERS: tuple[str, ...] = (
    "probe/drift",
    "probe/kl",
    "probe/loss",
    "policy/entropy",
    "cost/budget_fraction",
)
"""Wire signals this module hands to ``attach(signals=...)``.

``attach`` self-wires only the three gradient-domain names it recognises
(``GRAD_SENSOR_KINDS``) and refuses anything else declared-but-unsupplied, which
is right: guessing that ``probe/anything`` should be fed from the gradient domain
is the silent mis-wiring the contract exists to make impossible. Everything else a
preset or a preserve entry can declare is produced here, and
``actuator.recipes.backends.TRL.producers`` declares the union of the two so
``actuator validate`` can match a recipe against it with no trainer stack. The two are
kept in step by hand: a signal the table lists and nothing here produces passes
compilation and is refused when the run attaches (the ``ValueError`` of
``attach._wire_signals``); one produced here and missing from the table is refused at
compilation as a signal the backend cannot supply."""


def _host_signals(
    trainer: Any, compiled: CompiledRecipe, config: Mapping[str, Any], *, run_dir: Path | None
) -> dict[str, Any]:
    """Readings for every non-gradient-domain signal this recipe declared.

    Reached only after ``compile_recipe`` has matched the recipe against
    :mod:`actuator.recipes.backends`, so an unproducible signal has already been
    refused with the operator's own key named. The ``FlowError`` fallbacks below
    are therefore the compiler and this table disagreeing — a defect, not an
    operator mistake, and it says so.
    """
    from actuator.adapters.trl.distill import distill_kl_signal
    from actuator.adapters.trl.trainers import (
        anchor_drift_signal,
        anchor_entropy_signal,
        anchor_loss_signal,
    )

    # The config being ATTACHED, not the compiled one. `_shadowed` rewrites the
    # run id, the budget and every controller's mode, so the WARM assembly's
    # StepBudget differs from the steered run's -- and `cost/budget_fraction`
    # divides by it. Reading `compiled.config` here would report the steered run's
    # denominator into `warm.jsonl`, which is an evidence artifact.
    declared = set(dict(config).get("signals", {}))
    out: dict[str, Any] = {}
    for wire in sorted(declared & set(APPLIANCE_PRODUCERS)):
        if wire == "probe/drift":
            out[wire] = anchor_drift_signal(_with_anchor(trainer, wire))
        elif wire == "policy/entropy":
            # The SAME forward the drift measurement runs on: `probe_last_token_hidden`
            # asks for hidden states and the model returns logits from the same call,
            # so entropy costs nothing beyond a softmax. Two sensors, one forward --
            # and the reason the two readings are stamped with the same step.
            out[wire] = anchor_entropy_signal(_with_anchor(trainer, wire))
        elif wire == "probe/loss":
            # The model's own loss on the frozen probes, from the logits of that same forward.
            out[wire] = anchor_loss_signal(_with_anchor(trainer, wire))
        elif wire == "probe/kl":
            out[wire] = distill_kl_signal(_with_tier(trainer, wire, "actuator_distill"))
        elif wire == "cost/budget_fraction":
            out[wire] = _budget_fraction_signal(config)
    return out


def _host_schedules(trainer: Any) -> dict[str, Any]:
    """Every feedforward curve this trainer can bind, or nothing.

    A schedule cannot travel in a recipe (``actuator.contract.loader.build``
    records why), and it cannot be built without the model. So the trainer is asked
    for it, and a trainer with no schedule supplies an empty map, which is what makes a
    recipe declaring a feedforward controller refuse at assembly rather than run
    open-loop.
    """
    schedules = getattr(trainer, "schedules", None)
    return dict(schedules()) if callable(schedules) else {}


def _with_anchor(trainer: Any, wire: str) -> Any:
    return _with_tier(trainer, wire, "actuator_anchor")


def _with_tier(trainer: Any, wire: str, attribute: str) -> Any:
    if not hasattr(trainer, attribute):  # pragma: no cover - compile refuses it
        raise FlowError(
            f"the signal {wire!r} is read off the {attribute!r} tier and the trainer "
            f"built for this recipe has none. compile_recipe should have refused this "
            f"against the backend capability table; reaching here means the compiler "
            f"and the producer table disagree, which is a defect in Actuator."
        )
    return trainer


def _budget_fraction_signal(config: Mapping[str, Any]) -> Any:
    """``cost_ceiling``'s input: how much of the StepBudget has been spent.

    The StepBudget is in the contract precisely so there is **one** derivation: a
    cost ceiling computed from a second one, such as a local step count, could
    disagree with the budget the trainer runs. This reads the same
    ``budget.total_optimizer_steps`` the recipe compiled and the trainer's
    ``max_steps`` both came from.
    """
    total = int(dict(config)["budget"]["total_optimizer_steps"])

    def fn(_host: Any, step: int) -> float:
        # (step + 1), not step. The control point fires at `on_step_end`, AFTER
        # optimizer.step() and global_step += 1, and the adapter makes the index
        # 0-based again -- so at control point k exactly k+1 optimizer steps of
        # the budget have been SPENT. Reporting `step / total` would report the
        # fraction spent *before* the step being reported on: off by one in the
        # direction that makes the series top out at (total-1)/total and puts a
        # ceiling at 1.0 permanently out of reach.
        return float(step + 1) / float(total) if total else 0.0

    return fn


# ---------------------------------------------------------------------------
# export + receipt
# ---------------------------------------------------------------------------


def save_model_and_tokenizer(source: tuple[Any, Any], path: Path) -> None:
    """The backend-native exporter: the weights and the tokenizer they were trained
    with, written by their own ``save_pretrained``, so a consumer of the artifact
    (chat, eval, a converter) loads one directory. Without the tokenizer, transformers
    builds a one-token tokenizer from the directory and encodes every text to nothing.

    The weights are written in shards of at most 5 GB, as Unsloth 2026.10.8 writes a merged
    model and as the Hub's checkpoints come (Qwen2.5-7B-Instruct's four). transformers 5.15.1
    defaults to ``"50GB"`` (``modeling_utils.py:3284``), one shard for a 7B; safetensors
    copies each GPU tensor of a shard to the CPU and keeps the copies until the whole shard
    is written (safetensors 0.8.0 ``torch.py:477-479``, ``:583``, ``:322-325``), so under
    that default one shard would hold a second copy of the whole model in host memory while
    it is written.

    A LoRA adapter (a PEFT model, whose own ``save_pretrained`` takes ``save_embedding_layers``)
    is always saved with ``save_embedding_layers=False``: no embedding layer whole that nothing
    trained. What the recipe's own setup trains there (``lora_args`` setting ``modules_to_save``,
    ``trainable_token_indices`` or ``target_parameters``, or ``lora.targets`` naming an embedding
    layer) is in the adapter's state as PEFT saves it, and a row of a cloned chat template that
    nothing trains is drawn again at the merge and at a resume by the same mean resize
    (transformers 5.15.1 ``modeling_utils.py`` ``_init_added_embeddings_weights_with_mean``: the
    old rows' mean, with their covariance scaled by 1e-9). Said outright, PEFT reads nothing from
    the Hub; its ``"auto"`` default would fetch the base model's ``config.json`` at the Hub's
    current revision, not the run's pinned one, to compare the two vocabularies (peft 0.21.2
    ``utils/save_and_load.py:298-329``). A whole model's save (transformers') takes no such
    argument and is given none."""
    import inspect

    model, tokenizer = source
    adapter = "save_embedding_layers" in inspect.signature(model.save_pretrained).parameters
    chosen = {"save_embedding_layers": False} if adapter else {}
    model.save_pretrained(path, max_shard_size="5GB", **chosen)
    tokenizer.save_pretrained(path)


_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
"""What PEFT's ``save_pretrained`` writes for an adapter (peft 0.21.2 ``utils/constants.py:400-401``,
``CONFIG_NAME`` and ``SAFETENSORS_WEIGHTS_NAME``), named here because the recipe tier imports no
peft."""


def _keep_adapter(saved: Path, target: Path, tokenizer: Any) -> None:
    """A sharded LoRA run's adapter, which PEFT's save wrote into ``saved`` (the folder
    ``appliance.gather_adapter`` saves into, ``appliance.saved_dir``), copied to ``target``
    beside the run's tokenizer, as :func:`save_model_and_tokenizer` writes an unsharded run's;
    the merge after training reads it there (``methods.merge_onto_base``)."""
    import shutil

    target.mkdir(parents=True, exist_ok=False)
    for name in _ADAPTER_FILES:
        shutil.copy2(saved / name, target / name)
    tokenizer.save_pretrained(target)


def export_stage(
    recipe: ApplianceRecipe, gate: Any, run_dir: Path, trainer: Any, staged: Any = None
) -> dict[str, Any]:
    """The flow's export step: the ship-gate, and an artifact.

    **The gate comes first, and it is what decides whether anything is exported.**
    Export is blocked if declared invariants silently broke, regardless of
    headline metrics. So a blocked gate exports **nothing** — no ``export-native``,
    not one marked uncertified: an artifact there is a thing somebody deploys, and the
    receipt's opinion of it does not travel with the bytes. The trained model is kept,
    as every competitor keeps it (Unsloth, Axolotl's ``output_dir``, TRL): the weights the
    final measurement scored stay at :data:`SCORED_EXPORT`, under that name and never as
    ``export-native``, and the adapter in :data:`ADAPTER_DIR`, on the same disk a passing run
    keeps; ``actuator export`` exports them only when given ``--export-anyway``, once the user
    has the verdict. The receipt's ``export.kept`` is their identity.

    Trained-model transforms use the backend's real ``save_pretrained`` surface.
    GGUF and MLX remain explicit adapter calls because they need
    a real installed converter and target-specific typing rather than an appliance
    default guessed after training.

    ``staged`` is the :class:`~actuator.actuators.export.ExportArtifact` of the bytes the
    final measurement scored (:data:`SCORED_EXPORT`, written by :func:`steer_and_guard`):
    a passing gate renames them to ``export-native`` with their identity unchanged, a
    blocking one keeps them where they are, with the LoRA adapter written before the gate
    (:data:`ADAPTER_DIR`). Training checkpoints the recipe asked for
    (``training.save_steps``) are kept for ``actuator resume``, and the note says so. Without
    ``staged`` (a direct caller) the trainer's model is written here.
    """
    base: dict[str, Any] = {
        "performed": False,
        "formats": [],
        "certified": gate.certified,
        "blocked": gate.blocks_export,
    }
    if gate.blocks_export:
        from actuator.adapters.trl.appliance import CHECKPOINTS_DIR

        base["note"] = (
            "EXPORT IS BLOCKED: a declared invariant regressed, so no model was "
            "exported. Actuator holds the export back rather than labelling it — an "
            "artifact on disk is a thing somebody deploys, and this "
            "receipt's verdict does not travel with the bytes."
        )
        kept = []
        if staged is not None:  # the weights the final measurement scored, where they are
            base["kept"] = staged.as_dict()
            kept.append(f"the weights the final measurement scored, in {SCORED_EXPORT}/")
        if (run_dir / ADAPTER_DIR).is_dir():  # finish() wrote it before the gate decided
            kept.append(f"the trained adapter, in {ADAPTER_DIR}/")
        if kept:
            base["note"] += (
                f" The trained model is kept in the run's folder, not exported: "
                f"{' and '.join(kept)}."
            )
        if staged is not None:
            base["note"] += (
                f" `actuator export {run_dir / SCORED_EXPORT} --export-anyway` exports it in "
                f"any format, though the gate blocked it."
            )
        if recipe.trainer_settings.save_steps and (run_dir / CHECKPOINTS_DIR).is_dir():
            base["note"] += (
                f" The training checkpoints in {CHECKPOINTS_DIR}/ are kept, because the recipe "
                f"asked for them (training.save_steps): they are what `actuator resume` "
                f"continues from, not an export."
            )
        return base

    from actuator.actuators.export import ExportRefused, export_backend_native

    target = run_dir / "export-native"
    try:
        if staged is not None:  # the bytes the final measurement scored, renamed
            if target.exists() or target.is_symlink():  # export.py's publish rule
                raise ExportRefused(
                    f"export destination {target} already exists; Actuator will not "
                    f"overwrite it"
                )
            os.replace(staged.path, target)
            report = replace(staged, path=str(target))  # the same bytes, one digest
        else:  # a direct caller
            model = getattr(trainer, "model", None)
            if model is None:
                base["note"] = (
                    "NOT EXPORTED — the completed flow supplied no trainer model to "
                    "the backend-native export stage. No artifact path was created."
                )
                return base
            report = export_backend_native(
                (model, trainer.processing_class), target, exporter=save_model_and_tokenizer
            )
    except ExportRefused as exc:
        base["note"] = f"NOT EXPORTED — {exc}"
        base["refused"] = str(exc)
        return base
    base.update(report.as_dict())
    base["performed"] = True
    base["formats"] = [report.format]
    base["note"] = (
        f"wrote {len(report.files)} backend-native file(s) at {report.path}; "
        f"artifact identity {report.digest}, exporter {report.exporter}. GGUF and "
        "MLX require an explicit real converter through actuator.actuators.export; "
        "this stage does not guess a deployment format."
    )
    return base


# ---------------------------------------------------------------------------
# the driver
# ---------------------------------------------------------------------------


def run_recipe(args: Any) -> int:
    """``actuator run``'s training stage, or the whole run in this one process. Returns a
    process exit code.

    Under :data:`TRAINING_STAGE_ENV`, in the process the launching process starts to train
    (every engine and every ``--gpus``), it runs the training stage only
    (:func:`_train`): the calibration, the training, the scored export (or a LoRA run's adapter
    alone under FSDP2 or on a 4-bit base, which :func:`after_training` merges) and
    :data:`TRAINED_FILE`, then ``EXIT_OK``. The launching process measured the original model
    before it (:func:`measure_reference`) and runs the stages after it (:func:`after_training`)
    once this process has exited and given the GPUs back. Under a multi-process launch every
    process runs the stage: each trains its share of the plant, the decision rank decides each
    control step for all of them, and only the writer rank (the same one) writes the scored
    export and the record (:func:`_writes_the_record`). A refusal, or a failure the user can
    fix, is written to :data:`REFUSED_FILE` for the launching process to print.

    A multi-process launch made without it (``accelerate launch`` or ``torchrun`` by hand) is
    refused before anything is spent: it leaves no process to measure the trained model once
    training has given the GPUs back.

    Outside both (a library caller, a test on a small model; the CLI never calls it there) it
    runs the same stages in this one process, composed: :func:`measure_reference`, the
    training stage, :func:`after_training`. A limit of that route: the final
    measurement then shares this process with whatever the trainer's libraries kept of the
    model."""
    recipe = None
    try:
        stage = os.environ.get(TRAINING_STAGE_ENV)
        processes = int(os.environ.get("WORLD_SIZE", "1"))
        if not stage and processes > 1:
            raise FlowError(
                f"Run it as `actuator run {args.recipe} --gpus {processes}` rather than with a "
                f"launch of your own (accelerate launch or torchrun): Actuator starts the "
                f"processes itself, so the trained model is measured once training has given "
                f"the GPUs back. Nothing was run."
            )
        recipe = load_recipe(args.recipe)
        if stage:
            recipe = _bind_handed_off_sources(recipe)
        compiled, run_dir = _begin(recipe, args)
        if stage or run_dir is None:  # a rank that is not the writer is always a stage's
            return _train(recipe, args, compiled, run_dir)
        recipe = measure_reference(
            recipe, Path(args.out or recipe.report),
            use_cache=not getattr(args, "no_cache", False),
            verbose=bool(getattr(args, "verbose", False)),
        )
        # Preparation may pin a mutable Hub locator. Compile the runtime copy so every later
        # consumer, including the receipt, carries the same bound recipe; the source digest
        # remains the user's unmodified recipe bytes.
        compiled = compile_recipe(recipe)
        _train(recipe, args, compiled, run_dir)
        return after_training(recipe, run_dir, args)
    except Exception as exc:
        _record_launched_refusal(args, recipe, exc)
        raise


def _record_launched_refusal(args: Any, recipe: ApplianceRecipe | None, exc: Exception) -> None:
    """The training stage's refusal (:data:`TRAINING_STAGE_ENV`, one process or many), and
    under a multi-process launch the writer rank's (or a failure the user can fix, in the CLI's
    own words: ``actuator.errors.plain_error``), as one sentence in :data:`REFUSED_FILE`, in
    the run directory the launcher reads (the stage's variable names it; else ``--out``, which
    a launch always passes, then ``--new-run-id``), whatever point of the run raised it, before
    this process's own ``claim_run_dir`` included (``refuse_before_spending``,
    ``_writes_the_record``). The writer is the decision rank, accelerate's main process, so its
    torch elastic ``RANK``. One process outside a training stage, or another rank: nothing is
    written (the CLI prints the refusal itself)."""
    stage = os.environ.get(TRAINING_STAGE_ENV)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        from actuator.adapters.trl.host import DECISION_RANK

        if int(os.environ.get("RANK", "0")) != DECISION_RANK:
            return
    elif not stage:
        return
    sentence = str(exc) if isinstance(exc, ActuatorRefusal) else plain_error(exc)
    if sentence is None:
        return
    if stage:
        run_dir = Path(stage)
    else:
        out = getattr(args, "out", None) or (recipe.report if recipe is not None else None)
        if out is None:
            return
        run_dir = Path(out) / (getattr(args, "new_run_id", None) or "")
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / REFUSED_FILE).write_text(sentence + "\n", encoding="utf-8")
    except OSError:  # the refusal still reaches the terminal through the CLI
        logger.warning("could not write %s in %s", REFUSED_FILE, run_dir)
    # Its record, by the same process and from the same exception, so the two agree: to the
    # file the launching process gave this stage (``errors.own_refusal_file``), which that
    # process takes as its own when it ends by this refusal (``cli/_main._cmd_run``).
    write_refusal(exc)


def _begin(recipe: ApplianceRecipe, args: Any) -> tuple[CompiledRecipe, Path | None]:
    """The run's start, before anything is spent: every refusal the document and this machine
    decide, then the run directory, claimed by the process that writes the record (``None`` on
    any other rank). Under :data:`TRAINING_STAGE_ENV` the launching process claimed it first;
    nothing of :data:`RUN_ARTIFACTS` is in it yet, so this claim passes on the same directory."""
    if recipe.transform.dataset is not None:  # a local file that is not there: refused as
        local_dataset_path(recipe.transform.dataset)  # missing, before a check reads its kind
    compiled = compile_recipe(recipe)
    # Everything refusable from the document alone is refused here, a missing local
    # dataset first (above), before any compute is spent; `validate` asks the same in
    # the same order, so nothing can pass validate and then die in run after a
    # reference measurement.
    refuse_before_spending(compiled)
    refuse_sampling_request(compiled, getattr(args, "qualify_every", None))
    if recipe.transform.backend == "trl":  # this machine's devices, the teacher's vocabulary
        from actuator.adapters.trl.appliance import refuse_unavailable

        refuse_unavailable(recipe)
    refuse_unavailable_engine(recipe)  # the mlx engine's machine and model
    writer = _writes_the_record(recipe, compiled, getattr(args, "qualify_every", None))
    run_dir = (
        claim_run_dir(
            Path(args.out or recipe.report), new_run_id=getattr(args, "new_run_id", None)
        )
        if writer
        else None
    )
    _quiet_the_backend()
    return compiled, run_dir


def _train(
    recipe: ApplianceRecipe, args: Any, compiled: CompiledRecipe, run_dir: Path | None
) -> int:
    """The training stage: calibration, then the training run up to and including the scored
    export (:func:`steer_and_guard`), then :data:`TRAINED_FILE`. Returns ``EXIT_OK``. A rank
    that is not the writer (``run_dir`` ``None``) trains its share of the plant and writes
    nothing. The original model's measurement, whose scores calibration records, is read from
    its cache, where the launching process wrote it (:func:`measure_reference`).

    A stage that ends any other way (refused, failed, stopped) after the scored export was
    written, or while it was being written, removes it (:func:`_discard_scored_export`): the
    launching process measures it only after a stage that ended with its record."""
    try:
        return _training_stage(recipe, args, compiled, run_dir)
    except BaseException:
        if run_dir is not None:
            _discard_scored_export(run_dir)
        raise


def _training_stage(
    recipe: ApplianceRecipe, args: Any, compiled: CompiledRecipe, run_dir: Path | None
) -> int:
    """:func:`_train`, its stages in order."""
    from actuator.cli._main import EXIT_OK

    packs = {name: load_pack(name) for name in dict.fromkeys(compiled.probes) if is_pack(name)}
    # The qualification-sampling producer. Opt-in per run: the CLI or a
    # programmatic caller supplies the cadence; absent, nothing about the run changes.
    qualify_every = getattr(args, "qualify_every", None)
    if run_dir is None:
        # Not the writer: this process trains its share of the plant and applies the
        # decision rank's packages; the writer writes the scored export and the record.
        steer_and_guard(recipe, compiled, packs, None, qualify_every=qualify_every)
        return EXIT_OK
    verbose = bool(getattr(args, "verbose", False))
    reference = baseline(
        recipe, packs, reference_cache_dir(run_dir, Path(args.out or recipe.report)),
        scorers=_scorers(recipe, compiled, packs),
    )
    stages: list[StageRecord] = []

    started = time.perf_counter()
    _phase(run_dir, "train", "started")  # calibration's steps are the training's first
    compiled, calibration, inputs = _calibrate(recipe, compiled, reference, run_dir)
    stages.append(
        StageRecord(
            "calibrate (WARM + SETPOINT_CAL + plant ID)",
            "resolved"
            if calibration["resolved"]
            else (
                "authorized"
                if calibration.get("plant_id")
                else ("unreachable" if calibration["pv_range"] else "nothing to resolve")
            ),
            time.perf_counter() - started,
            calibration["note"],
        )
    )
    _say(verbose, f"calibrate: {calibration['note']}")

    compiled = _stand_down_unresolved(compiled, calibration)

    started = time.perf_counter()
    contract_receipt, audit_path, trainer, training, staged, merge, exported = steer_and_guard(
        recipe, compiled, packs, run_dir, qualify_every=qualify_every
    )
    if exported is None:  # the mlx engine, whose fuse is its training's: no stage of writing
        _phase(run_dir, "train", "done")
    steps = trainer.state.global_step if trainer is not None else training.get("steps")
    # The training alone; the scored export it ends with is a stage of its own (below).
    trained = time.perf_counter() - started - (exported or 0.0)
    stages.append(
        StageRecord(
            "train (control omitted)",
            "completed",
            trained,
            f"{steps} steps; no control system was attached",
        )
        if contract_receipt is None
        else StageRecord(
            "steer + guard",
            str(contract_receipt.get("status", "unknown")),
            trained,
            f"{contract_receipt.get('steps')} steps, "
            f"{contract_receipt.get('decision_records')} decision records",
        )
    )
    _say(verbose, f"{stages[-1].name}: {stages[-1].detail}")
    if exported is not None:
        stages.append(
            StageRecord(
                "scored export (merge, write, hash)",
                "written",
                exported,
                f"the trained model's bytes the gate scores: {staged.path}",
            )
            if staged is not None
            else StageRecord(
                "adapter for the merge (written)",
                "written",
                exported,
                f"the trained adapter, merged into the model once training has ended: "
                f"{run_dir / ADAPTER_DIR}",
            )
        )
        _say(verbose, f"{stages[-1].name}: {stages[-1].detail}")
    (run_dir / TRAINED_FILE).write_text(
        json.dumps(
            {
                "contract_receipt": contract_receipt,
                "audit_path": audit_path,
                "training": training,
                "staged": None if staged is None else staged.as_dict(),
                "merge": merge,
                "stages": [stage.as_dict() for stage in stages],
                "calibration": calibration,
                "compile": inputs,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return EXIT_OK


def after_training(
    recipe: ApplianceRecipe, run_dir: Path, args: Any, log: Path | None = None
) -> int:
    """The run's stages after the training stage, in the launching process once the
    training stage's process has exited and given the GPUs back: for a LoRA run under FSDP2 or on
    a 4-bit base, the merge of the adapter the stage wrote into the 16-bit base and the scored
    export it writes (``methods.merged_export``: Axolotl's train-then-merge order, the merge
    outside training's processes, with the base on the run's GPUs first, in a process of its own
    by :func:`run_measurement`, so the merge leaves no CUDA context in this process while the
    trained model is measured and both measurements see the same free GPU memory; the opt-in
    ``transform.merge_back`` blend runs on the GPU here), then the final
    measurement (its own process, :func:`_final_measurement`), the scores, the ship-gate, the export
    (:func:`export_stage`, with the scored export and never a trainer) and the receipt, from
    :data:`TRAINED_FILE` and the original model's measurement in its cache
    (:func:`measure_reference` wrote it). The receipt's stage list is the run's, in its order:
    download and baseline from this process (:data:`_PREPARED`), calibration and training from
    the stage, the final measurement and the export from here. Returns the CLI's exit code:
    ``EXIT_BLOCKED`` when the gate blocks the export, else ``EXIT_OK``. ``log``: the merge's and
    the measurements' processes write their output there (:func:`run_measurement`).

    The trained model's scored bytes (:data:`SCORED_EXPORT`) take the gate's decision
    (:func:`export_stage`): promoted to the export where it passes, kept where they are, never as
    the export, where it blocks. A run that ends here before the gate decides, refused, failed or
    stopped, removes them
    (:func:`_discard_scored_export`): nothing reads them once the run has ended, and the folder's
    record says where it stopped (:data:`TRAINED_FILE`, written before this, and the trained
    model's measurements when they were taken)."""
    try:
        return _after_training(recipe, Path(run_dir), args, log)
    except BaseException:
        _discard_scored_export(Path(run_dir))
        raise


def _discard_scored_export(run_dir: Path) -> None:
    """Remove ``run_dir``'s :data:`SCORED_EXPORT`, and the blend :func:`_merge_back` stages
    beside it, when they are there: a run that ended before the gate decided on them leaves no
    model-sized folder that nothing will read. A removal that fails is said, never raised over
    the reason the run ended."""
    import shutil

    for name in (SCORED_EXPORT, SCORED_EXPORT + _BLEND):
        folder = run_dir / name
        try:
            if folder.is_dir():
                shutil.rmtree(folder)
        except OSError as exc:
            logger.warning("could not remove %s (%s)", folder, exc.strerror or exc)


def _after_training(recipe: ApplianceRecipe, run_dir: Path, args: Any, log: Path | None) -> int:
    """:func:`after_training`, its stages in order."""
    from actuator.actuators.export import ExportArtifact
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK

    record = run_dir / TRAINED_FILE
    try:
        trained = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorDefect(
            f"the training stage ended without its record {record} ({exc}), so this run's "
            f"verdict is unknown"
        ) from exc
    contract_receipt = trained["contract_receipt"]
    audit_path = trained["audit_path"]
    training = trained["training"]
    calibration = trained["calibration"]
    record = trained["staged"]  # None: the stage wrote the adapter alone, merged below
    # The recipe the stage trained: compiled again from what calibration compiled it with,
    # the controllers it left unresolved switched off as the stage switched them.
    compiled = _switch_off_unresolved(
        compile_recipe(
            recipe,
            calibration=trained["compile"]["setpoints"],
            identified_gains=trained["compile"]["identified_gains"],
        )
    )
    packs = {name: load_pack(name) for name in dict.fromkeys(compiled.probes) if is_pack(name)}
    scorers = _scorers(recipe, compiled, packs)
    cache_dir = reference_cache_dir(run_dir, Path(args.out or recipe.report))
    reference = baseline(recipe, packs, cache_dir, scorers=scorers, log=log)
    stages = [*_PREPARED, *(StageRecord(**stage) for stage in trained["stages"])]
    _PREPARED.clear()
    verbose = bool(getattr(args, "verbose", False))

    if record is None:  # merged now the stage's ranks are gone, in a process of its own
        from actuator.adapters.trl.appliance import synced_to_vllm, template_source

        _phase(run_dir, "save", "started")
        merged = run_measurement(
            {
                # The model's loads as the measurements take them (methods.merge_onto_base).
                "model": recipe.model,
                "tokenizer": recipe.tokenizer,
                # appliance._model_options' dtype for a LoRA run: the declared one, else the
                # checkpoint's own.
                "dtype": recipe.trainer_settings.dtype,
                "model_args": dict(recipe.model_args),
                "chat_template": template_source(recipe),
                "merge": {
                    "kind": recipe.transform.kind,
                    "vllm": synced_to_vllm(recipe),  # the base loads as the trained model's class
                    "adapter": str(run_dir / ADAPTER_DIR),
                    "trained": trained["merge"],
                    "export": str(run_dir / SCORED_EXPORT),
                },
            },
            "the trained adapter",
            doing="Merging",
            log=log,
        )
        _phase(run_dir, "save", "done")
        record, placed = merged["staged"], merged["placement"]
        where = ", ".join(placed["gpus"])  # measure._spread places nothing without a GPU
        if placed["cpu_gib"]:
            where += f", {placed['cpu_gib']} GiB of it in this computer's memory"
        stages.append(
            StageRecord(
                "merge + scored export (merge, write, hash)",
                "written",
                float(merged["seconds"]),
                f"the adapter merged into the 16-bit model on {where}: {record['path']}",
            )
        )
        _say(verbose, f"{stages[-1].name}: {stages[-1].detail}")
    staged = ExportArtifact(**{**record, "files": tuple(record["files"])})

    if recipe.transform.merge_back is not None:  # the blend is what the gate scores
        started = time.perf_counter()
        _phase(run_dir, "save", "started")
        staged = _merge_back(recipe, staged, run_dir)
        _phase(run_dir, "save", "done")
        stages.append(
            StageRecord("merge back", "merged", time.perf_counter() - started, staged.exporter)
        )
        _say(verbose, f"merge back: {staged.exporter}")

    _phase(run_dir, "measure_trained", "started")
    measured = _final_measurement(
        recipe, scorers, Path(staged.path), _scoring_numerics(recipe, reference), reference.batch,
        log=log,
    )
    _phase(run_dir, "measure_trained", "done")
    stages.append(
        StageRecord(
            "final measurement",
            "measured",
            float(measured.get("seconds") or 0.0),
            "the trained model's written bytes, scored in a process of its own as the "
            "original model was",
        )
    )

    final_scores, final_heldout = _scored(recipe.transform.reward, packs, scorers, measured)
    (run_dir / "final-completions.json").write_text(
        json.dumps(measured["completions"], indent=1)
    )
    kl = measured.get("kl")
    if measured["heldout"] is not None or measured["lm_eval"] or kl:
        (run_dir / FINAL_MEASUREMENTS).write_text(
            json.dumps(
                {
                    "heldout": measured["heldout"],
                    "lm_eval": measured["lm_eval"],
                    **({"kl": kl} if kl else {}),
                },
                indent=1,
            )
        )

    started = time.perf_counter()
    _phase(run_dir, "export", "started")
    gate = ship_gate(
        {
            name: (
                (reference.heldout, final_heldout)
                if name == HELDOUT
                else (reference.scores[name], final_scores[name])
            )
            for name in compiled.invariants
            if name != REFUSALS  # reported beside the verdict, never gated
        }
    )
    export = export_stage(recipe, gate, run_dir, None, staged)
    _phase(run_dir, "export", "done")
    stages.append(
        StageRecord("export + ship-gate", gate.status, time.perf_counter() - started, gate.reason)
    )

    applied_writes = dict((contract_receipt or {}).get("applied_writes") or {})
    outcomes = []
    checks = {check.probe: check for check in gate.checks}
    for entry in recipe.preserve:
        if entry.probe == REFUSALS:  # the receipt's refusals block, not a verdict
            continue
        if entry.probe == HELDOUT:  # always an invariant (_refuse_unmeasurable_checks)
            outcomes.append(
                heldout_outcome(
                    declared=entry.setpoint.text, kind=entry.setpoint.kind, check=checks[HELDOUT]
                )
            )
            continue
        controller, target, binding = _target_for(compiled, entry.probe)
        outcomes.append(
            outcome_for(
                probe=entry.probe,
                declared=entry.setpoint.text,
                kind=entry.setpoint.kind,
                reference=reference.scores[entry.probe],
                final=final_scores[entry.probe],
                target=target,
                # The operator declared the tolerance; the verdict is taken
                # against it. `no-regression` carries alpha 0.0, which is what it
                # means.
                tolerance=entry.setpoint.alpha,
                target_wire=binding.wire if binding else "",
                target_unit=binding.unit if binding else "",
                # "regulated toward X" is a claim about the plant, so it is read
                # off the contract receipt's *applied* writes rather than off the
                # existence of a controller. A guard-mode loop stages every write
                # and applies none.
                regulated=bool(controller and applied_writes.get(controller)),
            )
        )

    heldout = (
        None
        if final_heldout is None
        else heldout_check.block(
            reference.heldout,
            final_heldout,
            verdict=checks[HELDOUT].verdict,
            shown=heldout_check.examples(
                scorers["heldout"]["rows"], reference.heldout, final_heldout
            ),
            alpha=gate.alpha,
        )
    )
    # Which scorer summed each end's held-out NLL (measure._heldout), shown beside the placements.
    scored_by = {
        "original": (reference.measured.get("heldout") or {}).get("scorer"),
        "trained": (measured["heldout"] or {}).get("scorer"),
    }
    document = build_receipt(
        compiled=compiled,
        outcomes=outcomes,
        gate=gate,
        stages=[s.as_dict() for s in stages],
        contract=contract_receipt,
        evidence=_evidence(
            run_dir,
            cache_dir,
            audit_path,
            reference,
            final_scores,
            gate,
            calibration,
            _scoring_numerics(recipe, reference),
            batch_size=measured["batch"],
            heldout=heldout,
            placement={"original": reference.placement, "trained": measured.get("placement")},
            scorer=scored_by if any(scored_by.values()) else None,
            dataset=recipe.transform.dataset,
        ),
        packs={name: pack.as_dict() for name, pack in packs.items()},
        calibration=calibration,
        export=export,
        training=training,
        heldout=heldout,
        data=_data_block(recipe),
        kl=(
            None
            if not kl
            else {**kl, "against": _declared_source(recipe, "model")}
        ),
        refusals=_refusals_block(reference.scores, final_scores),
    )
    write_receipt(run_dir, document)
    if verbose:  # by default the CLI prints its short account from the receipt (cli/_main.py `_cmd_run`)
        for line in render_receipt(document, verbose=verbose):
            print(line)

    # 2, not 1. `1` would mean both "the gate blocked" and "an uncaught
    # exception reached the top", so a defect and a working rule would be the same
    # event to a shell. See actuator.cli._main.main for the scheme.
    return EXIT_BLOCKED if gate.blocks_export else EXIT_OK


_BLEND = ".blend"
"""The suffix of the folder :func:`_merge_back` writes its blend into, beside the scored export,
before the blend takes its place."""


def _merge_back(recipe: ApplianceRecipe, staged: Any, run_dir: Path) -> Any:
    """``transform.merge_back``: the trained model's scored bytes blended back toward the
    untouched model by mergekit (``actuator.doors.mergekit.merge_onto``, ``method`` and
    ``weight`` as declared: the trained model's share), and the blend put in their place, so
    the gate scores, and the export promotes, the blend. mergekit writes the original's config,
    and its tokenizer unless ``training.chat_template`` cloned a template onto the trained one,
    whose vocabulary may then differ: then the blend takes the trained tokenizer, special-token
    ids and generation config (``doors.mergekit.merge_onto``'s ``trained_tokenizer``). The LoRA
    adapter kept before the gate (:data:`ADAPTER_DIR`) is removed: alone, it is no longer the
    model the gate judges. Returns the blend's
    :class:`~actuator.actuators.export.ExportArtifact`, its exporter naming the blend."""
    import shutil

    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot
    from actuator.doors.mergekit import merge_onto

    merge, trained = recipe.transform.merge_back, Path(staged.path)
    blend = trained.with_name(trained.name + _BLEND)
    merge_onto(
        pinned_snapshot(recipe.model, HF_WEIGHTS),
        trained,
        blend,
        method=merge.method,
        weight=merge.weight,
        trained_tokenizer=recipe.trainer_settings.chat_template is not None,
    )
    shutil.rmtree(trained)
    os.replace(blend, trained)
    adapter = run_dir / ADAPTER_DIR
    if adapter.is_dir():  # finish() wrote it before the merge back
        shutil.rmtree(adapter)
    return replace(
        inspect_artifact(trained),
        exporter=f"mergekit {merge.method} of the trained model onto {recipe.model}, "
        f"weight {merge.weight}",
    )


def _data_block(recipe: ApplianceRecipe) -> dict[str, Any] | None:
    """The receipt's data block, from the ``split.json`` beside ``transform.dataset``:
    ``unused_columns`` (the source's columns that are not part of the form the trainer trains
    on; they may still ride to a reward), so the receipt names them as the preview and
    ``train``'s summary do; and ``revision_verified``, which the data step writes, as
    ``false`` only, when a pinned Hub dataset was read from the copy already on this computer
    because the Hub could not be asked or ``datasets``' own offline switch was on
    (``HF_DATASETS_OFFLINE``; ``datasets`` then reads its newest cached copy whatever the pin,
    5.0.1 ``load.py:800-841``). Each key is carried as recorded
    when present; ``None`` when the dataset is not a split or its record holds neither."""
    parts = split_parts(recipe.transform.dataset) if recipe.transform.dataset else None
    if parts is None:
        return None
    try:
        record = json.loads((parts["train"].parent / "split.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):  # split_parts read it a moment ago; a change since is not ours
        return None
    if not isinstance(record, dict):
        return None
    block: dict[str, Any] = {}
    if record.get("unused_columns") is not None:
        block["unused_columns"] = [str(name) for name in record["unused_columns"]]
    if "revision_verified" in record:
        block["revision_verified"] = bool(record["revision_verified"])
    if record.get("mix") is not None:  # several sources: the mix the data step realized
        block["mix"] = record["mix"]
    return block or None


def _baseline_detail(reference: Reference) -> str:
    """The baseline stage's detail: each pack's (and lm-eval task's) reason, the held-out rows'
    (or a container task set's unseen tasks') size and mean, and where the scores came from
    when they were not the run's own (:attr:`Reference.note`)."""
    parts = [score.reason for score in reference.scores.values()]
    held = reference.heldout
    if held is not None:
        unscored = sum(1 for value in held.values if value is None)
        unit = "task(s)" if held.metric == heldout_check.TASK_REWARD else "row(s)"
        parts.append(
            f"{HELDOUT}: {held.n} unseen {unit}"
            + (f" ({unscored} that could not be scored)" if unscored else "")
            + f", mean {held.metric} {held.mean:.4g}"
        )
    if reference.note:
        parts.append(reference.note)
    return "; ".join(parts)


HANDLED_LAUNCHES = (
    "`actuator run RECIPE --gpus N` trains on N GPUs, for full and LoRA training: each GPU "
    "holds the whole model (DDP, TRL's `multi_gpu.yaml`) unless the memory estimate puts an SFT "
    "run's training above one GPU, when the GPUs share it (FSDP2, TRL's `fsdp2.yaml`)."
)


def _writes_the_record(
    recipe: ApplianceRecipe, compiled: CompiledRecipe, qualify_every: int | None
) -> bool:
    """Whether this process writes the run's record: on one process, yes; under a
    multi-process launch, only the decision rank, as accelerate reads the launcher.

    Refused by name before any model work, each where the run would fail or fake after
    paid training: a launch accelerate cannot read (``WORLD_SIZE`` above the processes in
    its state, or a state it cannot complete), where every process would run the whole
    recipe into one report directory; a ``distill`` recipe under FSDP,
    or a full-weight recipe with a frozen reference (DPO, KTO, GRPO with a beta) under
    transformers' rank-0 loading on more than one process, whose frozen model FSDP leaves
    on the CPU or, under FSDP2, shards from zeros (FSDP1 unmeasured); DeepSpeed
    on more than one process, whose partitioned parameters the in-process merge reads; FSDP
    version 1 on more
    than one process with control attached, whose plain per-rank gradient shards the
    sensors would read as the whole plant; mid-run probe generation under FSDP on more than
    one process, which can hang once one rank reaches EOS first; and a recipe that needs
    the calibration passes, whose evidence is taken on one process."""
    from actuator.adapters.trl.appliance import launch_engine

    engine = launch_engine()
    fsdp = engine in ("FSDP1", "FSDP2")
    if fsdp and recipe.transform.kind == "distill":
        raise FlowError(
            f"`transform.kind: distill` under an FSDP launch is not handled: the teacher is "
            f"prepared as TRL's own distillation trainers prepare theirs, which under FSDP "
            f"leaves it on the CPU (TRL issue #2580), so its first forward fails against the "
            f"student's batch. {HANDLED_LAUNCHES} Run it with `--gpus N`, which trains "
            f"distillation with DDP and places the whole teacher on each GPU, or on one GPU "
            f"(leave out `--gpus`). Nothing was trained."
        )
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        return True
    from actuator.adapters.trl.appliance import launched_processes, rank0_loading
    from actuator.adapters.trl.host import DECISION_RANK

    processes, index = launched_processes(recipe)
    if processes != world_size:
        raise FlowError(
            f"WORLD_SIZE={world_size}, but accelerate reads {processes} process(es) from "
            f"this launch, so no process would know its rank and each would run the whole "
            f"recipe into one report directory. Run it as `actuator run RECIPE --gpus N`, which "
            f"starts the processes itself, or on one GPU (leave out `--gpus`). Nothing was trained."
        )
    if engine == "DEEPSPEED":
        raise FlowError(
            f"a DeepSpeed launch on {processes} processes is not handled: the merge and the "
            f"export read the trained parameters in this process, which ZeRO partitions. "
            f"{HANDLED_LAUNCHES} Nothing was trained."
        )
    if engine == "FSDP1" and not compiled.control_omitted:
        raise FlowError(
            f"FSDP version 1 on {processes} processes with control attached is not handled: "
            f"its gradients are plain per-rank shards, so the gradient sensors and the "
            f"interlock would read each rank's shard as the whole plant. The handled route is "
            f"FSDP2's. {HANDLED_LAUNCHES} Run it that way, or omit control. Nothing was trained."
        )
    kind, beta = recipe.transform.kind, recipe.trainer_settings.beta
    # The full-weight runs that load a frozen reference: DPO and KTO's, which the appliance
    # loads (`appliance._dpo`, `methods.build_method_trainer`), and GRPO's, which TRL builds
    # when its beta is above 0 (`grpo_trainer.py:979-995`). Under LoRA the reference is the
    # adapter-disabled policy and nothing is loaded.
    if rank0_loading() and recipe.lora is None and (
        kind in ("dpo", "kto") or (kind == "grpo" and beta is not None and beta > 0)
    ):
        remedy = (
            "Train a LoRA adapter (`lora:`), or run it with `--gpus N`, which trains it with "
            "DDP. With `--fsdp_cpu_ram_efficient_loading false` TRL would build this reference "
            "with `device_map=\"auto\"` (grpo_trainer.py:987-995), which TRL's own comment says "
            "fails in distributed training (:991); that route is unmeasured."
            if kind == "grpo"
            else "Train a LoRA adapter (`lora:`), or run it with `--gpus N`, which trains it "
            "with DDP."
        )
        raise FlowError(
            f"`transform.kind: {kind}` with full weights under FSDP's rank-0 loading on "
            f"{processes} processes is not handled: its frozen reference model loads as zeros "
            f"on every process but the first (`fsdp_cpu_ram_efficient_loading`, which TRL's "
            f"`fsdp2.yaml` and accelerate's launcher turn on). Under FSDP2 nothing syncs it "
            f"before TRL shards it (TRL issue #5386), so the run would train against "
            f"a different reference and report nothing wrong; under FSDP1 TRL passes "
            f"`sync_module_states`, which should broadcast it, but that is unmeasured here, so "
            f"it is refused too. {remedy} Nothing was trained."
        )
    if fsdp and (recipe.probe_scores is not None or qualify_every is not None):
        raise FlowError(
            f"mid-run probe generation (`probe_scores`, `--qualify-every`) under an FSDP "
            f"launch on {processes} processes can hang: every rank generates through the "
            f"sharded model, and transformers keeps the ranks generating together only for "
            f"ZeRO-3 and FSDP-managed modules (generation/utils.py:2244-2249), which "
            f"accelerate's FSDP (either version) does not mark, so a rank that reaches EOS "
            f"first stops while the others wait for it. Drop them, or change the recipe so its "
            f"training fits one GPU (a LoRA adapter, `lora:`, or a shorter "
            f"`training.max_length`), which `--gpus N` then trains with DDP. Nothing was trained."
        )
    calibrated = sorted({*compiled.unresolved, *compiled.ungained})
    if calibrated:
        raise FlowError(
            f"controllers {calibrated} need the calibration passes (SETPOINT_CAL for a "
            f"relative setpoint, plant identification for an undeclared gain), and their "
            f"evidence is taken on one process; this launch has {processes}. Declare the "
            f"setpoint in the sensor's own units and the gains, or train on one GPU (leave out "
            f"`--gpus`). Nothing was trained."
        )
    return index == DECISION_RANK


def controller_block(config: Mapping[str, Any], cid: str) -> dict[str, Any] | None:
    """One controller's compiled block, wherever it ended up.

    Kept as a free function for callers that hold a config rather than a
    ``CompiledRecipe``; the enumeration itself lives in one place so "which
    controllers exist" has a single answer. The block is **live**, so a caller
    that owns the config can edit through it.
    """
    from actuator.recipes.compile import _assembled_loops

    for found, block, _parent in _assembled_loops(config):
        if found == cid:
            return block
    return None


def _stand_down_unresolved(
    compiled: CompiledRecipe, calibration: dict[str, Any]
) -> CompiledRecipe:
    """A controller SETPOINT_CAL could not resolve is switched **off**, not left armed.

    A controller that keeps its placeholder does not steer nothing: the placeholder is
    ``{"kind": "absolute", "value": 0.0}``, and on a strictly positive drift PV a
    target of zero is the most aggressive setpoint expressible — the loop would
    steer as hard as its bounds allow, at a number nobody measured. ``off`` is the
    mode that makes "steers nothing" literally true, and it is recorded on the
    receipt rather than applied quietly.
    """
    if not compiled.unresolved:
        return compiled
    note = (
        f"controllers {list(compiled.unresolved)} were switched OFF for the steered "
        f"run: SETPOINT_CAL produced no setpoint for them, and the structurally "
        f"valid placeholder they carry (absolute 0.0) is a target nobody measured. "
        f"A loop steering at a placeholder is worse than a loop that does not run."
    )
    calibration["stood_down"] = list(compiled.unresolved)
    calibration["note"] = f"{calibration['note']}  {note}"
    logger.warning("%s", note)
    return _switch_off_unresolved(compiled)


def _switch_off_unresolved(compiled: CompiledRecipe) -> CompiledRecipe:
    """:func:`_stand_down_unresolved`'s change to the recipe alone, with nothing recorded:
    every controller still unresolved switched off. :func:`after_training` compiles the
    stage's recipe again with it."""
    if not compiled.unresolved:
        return compiled
    config = deep_copy_config(compiled.config)
    for cid in compiled.unresolved:
        block = controller_block(config, cid)
        if block is None:
            continue
        if "mode" in block:
            block["mode"] = "off"
        else:
            # A composed selector child carries no mode of its own -- the selector
            # owns that. The kernel's own disabled-controller semantics are the
            # equivalent: `PIController.enabled` is False at k_p == k_i == 0 and
            # `update()` short-circuits, so no integral accrues either.
            block["k_p"] = 0.0
            block["k_i"] = 0.0
    return replace(compiled, config=config)


def _target_for(
    compiled: CompiledRecipe, probe: str
) -> tuple[str | None, float | None, Any]:
    """``(controller id, resolved target, sensor binding)`` for one probe.

    **Walks the assembled loops**, not ``recipe.controllers``, which holds only the
    operator-declared controllers. This function decides two receipt fields —
    ``regulated`` and the ``resolved target`` row — so reading
    ``recipe.controllers`` would make the receipt of a recipe whose steering comes
    from a preset say *"properties regulated: none"* and print no target even when
    the loop applied a write on every step.

    The binding rides back with the number because the number is in the **fast
    PV's** units — a hidden-state MSE — while the probe's reference and final
    scores beside it on the receipt are score fractions. An unresolved placeholder
    is reported as no target at all rather than as ``0``, which on a strictly
    positive drift PV is the most aggressive setpoint expressible.
    """
    for cid, block, parent in compiled.loops():
        if not _regulates(compiled, cid, block, probe):
            continue
        setpoint = block.get("setpoint", {})
        # A composed child's writes are staged through its parent selector, which
        # is what `applied_writes` is keyed by -- so the id handed back is the one
        # the contract receipt will know.
        attributed = parent or cid
        if cid in compiled.unresolved or setpoint.get("kind") != "absolute":
            return attributed, None, _binding_for(compiled, probe)
        return attributed, float(setpoint["value"]), _binding_for(compiled, probe)
    return None, None, None


def _regulates(
    compiled: CompiledRecipe, cid: str, block: Mapping[str, Any], probe: str
) -> bool:
    """Whether this compiled loop regulates ``probe`` — from the recorded linkage."""
    recorded = block.get("regulates")
    if recorded is not None:
        return bool(recorded == probe)
    measurement = str(block.get("measurement") or "")
    if not measurement.startswith("signal:"):
        return False
    wire = measurement.split(":", 1)[1]
    for entry in compiled.recipe.preserve:
        if entry.probe == probe and entry.sensor is not None:
            return compiled.sensors[wire].registry == entry.sensor if wire in compiled.sensors else False
    return False


def _binding_for(compiled: CompiledRecipe, probe: str) -> Any:
    for entry in compiled.recipe.preserve:
        if entry.probe == probe and entry.sensor is not None:
            for binding in compiled.sensors.values():
                if binding.registry == entry.sensor:
                    return binding
    return None


def _evidence(
    run_dir: Path,
    cache_dir: Path,
    audit_path: str | None,
    reference: Reference,
    final_scores: Mapping[str, PackScore],
    gate: Any,
    calibration: Mapping[str, Any],
    numerics: tuple[str, str | None],
    *,
    batch_size: int | None = None,
    heldout: Mapping[str, Any] | None = None,
    placement: Mapping[str, Any] | None = None,
    scorer: Mapping[str, Any] | None = None,
    dataset: str | None = None,
) -> list[EvidenceBundle]:
    """One bundle per claim the receipt makes. The ship-gate claim records the
    ``numerics`` (device, dtype, and the measurement ``batch_size``) both measurements
    scored at, beside them each measurement's ``placement`` (``original`` and ``trained``: the
    GPUs, and how much of the model was in this computer's memory, ``measure._placement``; a
    model larger than the GPUs computes on them in the same numerics, more slowly) and, where the
    held-out check summed a teacher-forced NLL, each one's ``scorer`` (``fused`` or ``unfused``,
    ``measure._heldout``: the fused scorer runs only where the head sits on a GPU, so two
    placements can score the two ends differently, by rounding), the held-out
    check's block, and the trained model's held-out and lm-eval measurements
    (:data:`FINAL_MEASUREMENTS`) beside its pack completions.

    With control omitted (``audit_path`` is ``None``) there is no controlled run and
    no audit log, so that claim has no bundle and the ship-gate verdict rests on the
    final completions alone, beside the reference bundle it is compared with.

    Where ``dataset`` (``transform.dataset``) is a split the data step wrote inside ``run_dir``,
    as ``actuator train`` writes it, the split is a claim's artifacts too
    (:func:`_split_artifacts`): its record, which lists each part's rows of the source, and the
    parts the run trained on and was judged on.
    """
    from actuator.contract.records import audit_log_parts

    reference_file = cache_dir / f"reference-{reference.key}.json"
    active_audit = None if audit_path is None else Path(audit_path)
    retained_audits = (
        [] if active_audit is None
        else [path for path in audit_log_parts(active_audit) if path != active_audit]
    )
    calibration_paths = [
        run_dir / str(path) for path in calibration.get("audit_paths", ())
    ]
    missing_calibration = [path for path in calibration_paths if not path.is_file()]
    if missing_calibration:
        raise FlowError(
            "calibration evidence promised audit path(s) that are missing or not "
            f"files: {[str(path) for path in missing_calibration]}. Refusing receipt "
            "creation rather than silently dropping gain provenance."
        )
    bundles = [
        bundle_for(
            "the untouched model's measurement",
            root=run_dir,
            artifacts=[reference_file],
            comparison={name: s.as_dict() for name, s in reference.scores.items()},
        ),
        bundle_for(
            "the ship-gate verdict",
            root=run_dir,
            run_record=active_audit,
            artifacts=[
                *retained_audits,
                run_dir / "final-completions.json",
                *[path for path in (run_dir / FINAL_MEASUREMENTS,) if path.is_file()],
            ],
            comparison={
                "status": gate.status,
                "checks": [c.as_dict() for c in gate.checks],
                "final": {name: s.as_dict() for name, s in final_scores.items()},
                "numerics": {
                    "device": numerics[0], "dtype": numerics[1], "batch_size": batch_size,
                },
                **({"placement": dict(placement)} if placement is not None else {}),
                **({"scorer": dict(scorer)} if scorer is not None else {}),
                **({"heldout": dict(heldout)} if heldout is not None else {}),
            },
        ),
    ]
    if active_audit is not None:
        bundles.insert(
            1,
            bundle_for(
                "the controlled run",
                root=run_dir,
                run_record=active_audit,
                artifacts=[*retained_audits, run_dir / "contract-receipt.txt"],
                comparison={},
            ),
        )
    if calibration_paths:
        bundles.append(
            bundle_for(
                "the plant-identified gains",
                root=run_dir,
                # The second pass owns the AUTHORIZE record; earlier range/ID
                # logs remain artifacts so every producer behind the gain is
                # independently hashed into the same receipt claim.
                run_record=calibration_paths[-1],
                artifacts=calibration_paths[:-1],
                comparison={"plant_id": dict(calibration.get("plant_id", {}))},
            )
        )
    samples_path = run_dir / QUALIFICATION_SAMPLES_FILE
    if samples_path.is_file():
        # The qualification-sampling artifact is pinned like every other run
        # artifact: the next run's gate reads these bytes, so the receipt hashes
        # them. The claim stays modest — these are samples, not a verdict.
        #
        # Guarded: this is the one place the receipt builder parses a file it
        # did not just serialize itself, and an unguarded `json.loads` here
        # would turn a damaged artifact into a bare JSONDecodeError at receipt
        # time — after the whole run — which the CLI reports as an internal
        # defect. `write_qualification_samples` is atomic, so a malformed
        # document means something outside this run wrote or truncated it, and
        # that is a refusal naming the file.
        try:
            document = json.loads(samples_path.read_text())
        except (OSError, ValueError) as exc:
            raise FlowError(
                f"the qualification-samples artifact at {samples_path} could not "
                f"be read back to pin it into the receipt ({type(exc).__name__}: "
                f"{exc}). It is written atomically by this run, so a damaged file "
                f"means it was replaced or truncated from outside the run. "
                f"Refusing receipt creation rather than claiming evidence whose "
                f"content cannot be described."
            ) from None
        if not isinstance(document, Mapping):
            raise FlowError(
                f"the qualification-samples artifact at {samples_path} is a "
                f"{type(document).__name__}, not a samples document. Refusing "
                f"receipt creation rather than pinning bytes the receipt cannot "
                f"describe."
            )
        bundles.append(
            bundle_for(
                "the sensor-qualification samples (paired fast PV / ground "
                "truth, bound to this plant; the qualification gate is recomputed by "
                "whoever consumes them)",
                root=run_dir,
                run_record=active_audit,
                artifacts=[samples_path],
                comparison={
                    "plant": dict(document.get("plant", {})),
                    "cadence_steps": document.get("cadence_steps"),
                    # What the two columns mean. The convention is
                    # inside the hashed bytes either way; it is restated here
                    # for the same reason the cadence is — a receipt reader
                    # should not have to open the artifact to know how the
                    # series were paired.
                    "alignment": document.get("alignment"),
                    "wires": sorted(dict(document.get("signals", {}))),
                    "checkpoints": {
                        name: len(block.get("steps", ()))
                        for name, block in dict(document.get("signals", {})).items()
                    },
                },
            )
        )
    split = _split_artifacts(run_dir, dataset)
    if split:
        bundles.append(
            bundle_for(
                "the data split the run trained on and was judged on (split.json lists each "
                "part's rows of the source)",
                root=run_dir,
                artifacts=split,
                comparison={},
            )
        )
    return bundles


def _split_artifacts(run_dir: Path, dataset: str | None) -> list[Path]:
    """The files of the split ``dataset`` names (``data.rows.split_parts``): its record,
    ``split.json``, then its parts, ``train``, ``dev`` where it holds one, and ``unseen``, when
    every one of them is inside ``run_dir``, as ``actuator train`` writes a split into its run's
    folder; else none. A split outside the run's folder (the folder ``actuator resume`` resumed
    from holds it; a recipe run with another ``--out``) is not pinned, so ``actuator explain``
    re-hashes no file of another folder for it."""
    parts = split_parts(dataset) if dataset else None
    if parts is None:
        return []
    files = [parts["train"].parent / "split.json", *parts.values()]
    root = run_dir.resolve()
    return files if all(path.resolve().is_relative_to(root) for path in files) else []


def _say(verbose: bool, message: str) -> None:
    if verbose:
        print(f"[actuator] {message}")


def _quiet_the_backend() -> None:
    """Silence transformers' own narration, never Actuator's own warnings.

    The distinction is the point. transformers narrates tokenizer alignment and
    download etiquette on every run; those are facts about the library, not about
    this run. Actuator's own warnings — the forced
    ``restore_callback_states_from_checkpoint``, the StepBudget override, the
    blind-grad-sensing refusal — stay at WARNING, because each one reports a
    condition that is costly to find when it is silent. Nothing else is chosen by
    library here: without ``-v`` the training stage's whole output goes to the run's
    log (``cli/launch.py`` ``TRAINING_LOG``), not to the terminal.
    """
    from actuator.adapters.trl.appliance import quiet_backend_logging

    quiet_backend_logging()

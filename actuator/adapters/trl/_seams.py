"""Version pins and the import-time seam probe. **TRL churn is proven.**

TRL's stable-trainer seams were rewritten for 1.x: the v0.x override points
(``get_batch_loss_metrics``, ``concatenated_forward``) do not exist in the stable trainers at
all.

So this module does two things, and the second is the one that matters:

1. **Minor-version pins.** A patch bump is fine; a minor bump is a seam review.
2. **A structural probe.** Version numbers are a proxy; the seams are the fact.
   The probe asserts the surfaces the adapter actually composes against, and it
   deliberately checks only *public, contractual* surface — never a private method
   name. That distinction is not theoretical: between transformers 5.14.1 and
   5.15.0 the inner training loop moved from ``Trainer._inner_training_loop`` to
   ``Trainer._run_epoch``, and every line number shifted by ~12,
   while every semantic the adapter depends on held exactly.

**TRL 1.9.2, transformers 5.14.1 -> 5.15.0**, read in the installed wheels:

* TRL 1.9.2: ``compute_loss`` :1725, ``_compute_loss``
  :1329, ``_compute_loss_liger`` :1221, ``self.beta`` :760, ``loss_types`` /
  ``loss_weights`` :762-763, ``model_accepts_loss_kwargs = False`` :925,
  SFT ``compute_loss`` :1700, GRPO ``compute_loss`` :2910.
* transformers moved 5.14.1 -> 5.15.0: ``on_step_end`` :1787 -> :1799,
  ``accelerator.backward`` :1949 -> :1961. **Every load-bearing semantic holds**:
  ``on_step_end`` still fires inside ``if do_sync_step:`` (once per optimizer
  step), ``_maybe_log_save_evaluate`` still consumes ``should_save`` /
  ``should_evaluate`` in the same step, ``ExportableState`` is unchanged, and
  ``restore_callback_states_from_checkpoint`` still defaults to ``False``.

**TRL 1.9.2 -> 1.14.2.** The probe passes;
``compute_loss`` :1725 -> :1783, ``_compute_loss`` :1329 -> :1341, ``self.beta`` :760 ->
:777, ``loss_types`` / ``loss_weights`` :762-763 -> :779-780,
``model_accepts_loss_kwargs = False`` :925 -> :960, every semantic the adapter composes
against held. 1.9.2's ``_compute_loss_liger`` is gone: the Liger path runs ``_compute_loss``
(:1785-1795), which reads ``self.beta`` (:1483), so the host's ``self.beta`` write reaches
the Liger loss too. 1.15.0 and 1.16.0 pass this probe too, yet break a seam it cannot see
(their fused LM head: the distillation KL loses its gradient), which is why the pin stops at
1.14.

**accelerate 1.14.0 -> 1.15.0.** Read as
text in 1.15.0's wheel (sha256 ``97eacca0...``, the one ``uv.lock`` records) beside 1.14.0's.
Unchanged: ``PartialState.__init__`` (``state.py:177``; ``timeout`` still reaches
``init_process_group`` through its keyword arguments, :244, :285), ``parse_flag_from_env``
(``utils/environment.py:83``), ``broadcast_object_list`` (``utils/operations.py:675``), all
three still exported from ``accelerate.utils``, and ``Accelerator.unwrap_model``
(``keep_fp32_wrapper``), ``set_trigger``, ``check_trigger``, ``num_processes``,
``is_main_process`` and ``distributed_type``. ``DistributedType`` keeps ``NO``, ``MULTI_GPU``
and ``FSDP`` (``utils/dataclasses.py:625-634``), and the FSDP plugin reads ``FSDP_VERSION``,
1 by default (:1830-1831). ``accelerate launch`` keeps ``--num_processes``, ``--config_file``,
``--mixed_precision``, ``--no_python`` and ``--fsdp_offload_params`` and still exports
``ACCELERATE_USE_FSDP``, ``FSDP_VERSION`` and ``FSDP_OFFLOAD_PARAMS``
(``utils/launch.py:305-316``; ``commands/utils.py``, which keeps a typed flag over the
config, is unchanged). A frozen non-floating 4-bit weight is still left out of FSDP2's shards
(``utils/fsdp_utils.py:795-810``). One change reaches Actuator: ``get_max_memory``
(``utils/modeling.py:757``) leaves out its ``cpu`` entry on an integrated CUDA device, whose GPU
shares this computer's memory (``:820-829``). ``measure._spread`` keeps the ``cpu`` entry where
there is one (transformers' reading of it); on such a device there is none, so its map
places nothing in this computer's memory beyond the GPU's own entry (transformers 5.15.1
``integrations/accelerate.py:569-571`` adds only ``disk``), and a model larger than that entry is
refused as a disk placement. The pin is 1.15 for #4171, a tied model's input and output
embeddings sharded in one ``fully_shard`` group (``utils/fsdp_utils.py:867-878``; on this code,
one 10-step ``actuator train`` of ``Qwen/Qwen2.5-0.5B-Instruct``, whose embeddings are tied,
trains under ``--gpus 2 --fsdp-offload`` on two RTX 3090s), and #4206, the FSDP2 + PEFT
``FULL_STATE_DICT`` save that kept only rank 0's adapter shard.

**Two load-time surfaces of transformers 5.15.1 that are not its public API** (:func:`load_hooks`).
Under ``quantization: nf4`` a mixture-of-experts model's experts are held in 4 bits as they load
(``appliance._experts_in_4bit``, Axolotl's ``quantize_moe_experts`` method), which needs the two
places transformers' loader offers no option for: ``core_model_loading.set_param_for_module``,
which sets each loaded or converted tensor on its module, one at a time, called by its module
name from the load loop (``core_model_loading.py:1317``, ``:1730-1737``); and
``modeling_utils.caching_allocator_warmup``, which reserves the size every parameter will take
on the GPU before any loads (``:5017``, called by its module name at ``:4426-4428``), counting a
3-D expert parameter at 16 bits whatever happens to it after. Neither name is private, neither
is documented; so they are not in the import-time probe (public surface only), but checked where
the pass uses them, and a change of either is a :class:`SeamError` naming it.
"""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)

__all__ = [
    "PINNED_MINORS",
    "SeamError",
    "SeamReport",
    "SeamVersionError",
    "check_seams",
    "installed_versions",
    "load_hooks",
]

OVERRIDE_ENV = "ACTUATOR_TRL_ALLOW_UNPINNED"
"""Set to ``1`` to downgrade the version refusal to a warning.

Deliberately does **not** disable the structural probe: a version you have chosen
to accept is a judgement call, but a seam that is actually missing is a broken
adapter either way.
"""

PINNED_MINORS: dict[str, tuple[int, int]] = {
    "trl": (1, 14),
    "transformers": (5, 15),
    "torch": (2, 13),
    "accelerate": (1, 15),
}
"""``package -> (major, minor)``. trl 1.14.2 was verified installed beside transformers
5.15.0, torch 2.13.0 and accelerate 1.14.0 (CPython 3.12.7, arm64 macOS); accelerate 1.15.0
was read in its wheel, as the module docstring says.

datasets is not here: no seam the adapter composes against is
datasets', and the pins give it two minors, both valid: 4.8 where [unsloth] is installed
(Unsloth needs ``datasets<5.0.0``) and 5.0 elsewhere, so an exact minor here would refuse
one platform or the other at import. pyproject.toml's ``datasets>=4.7,<5.1`` bounds it.
"""


class SeamError(ActuatorRefusal, RuntimeError):
    """A seam the adapter composes against is missing or has changed shape."""


class SeamVersionError(SeamError):
    """An installed minor version is outside the verified pins."""


@dataclass(frozen=True)
class SeamReport:
    """What the probe found, rendered into every receipt.

    ``TRLHost.seam_report`` holds it and ``AttachedRun.receipt()["seams"]`` prints
    it, so *"a run records its substrate"* is a property of the record rather than
    a claim in this docstring.
    """

    versions: dict[str, str]
    pinned: dict[str, str]
    drifted: tuple[str, ...]
    ok: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "versions": dict(self.versions),
            "pinned": dict(self.pinned),
            "drifted": list(self.drifted),
            "ok": self.ok,
        }


def installed_versions() -> dict[str, str]:
    """Installed version strings for every pinned package (``"absent"`` if missing)."""
    out: dict[str, str] = {}
    for name in PINNED_MINORS:
        try:
            module = __import__(name)
            out[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:  # noqa: BLE001 - see below
            # Deliberately blind. This function's whole job is to *report* what the
            # environment looks like, including when the environment is broken; a
            # half-installed package can raise almost anything at import, and a
            # version probe that propagates it turns "your stack is wrong" into an
            # unrelated traceback from inside Actuator.
            out[name] = "absent"
    return out


def _minor_of(version: str) -> tuple[int, int] | None:
    parts = version.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


def _check_versions(strict: bool) -> tuple[dict[str, str], tuple[str, ...]]:
    versions = installed_versions()
    drifted: list[str] = []
    detail: list[str] = []
    for name, pin in PINNED_MINORS.items():
        found = versions[name]
        got = _minor_of(found)
        if got is None or got != pin:
            drifted.append(name)
            have = "not installed or does not import" if found == "absent" else f"{found} here"
            detail.append(f"{name} is {have}, and {pin[0]}.{pin[1]}.x is needed")
    if drifted and strict:
        raise SeamVersionError(
            f"Actuator does not run on the library versions installed here: {'; '.join(detail)}. "
            f"Install the versions it pins (from the folder you cloned, run sh scripts/install.sh "
            f"--source ., giving it a new folder with --dir or deleting actuator-env first), or "
            f"set {OVERRIDE_ENV}=1 to run on these at your own risk."
        )
    if drifted:
        logger.warning(
            "%s is set; accepting unpinned trainer stack:\n%s",
            OVERRIDE_ENV,
            "\n".join(detail),
        )
    return versions, tuple(drifted)


def _check_structure() -> None:
    """Probe the seams themselves. Public surface only — never a private name."""
    try:
        from transformers import TrainerCallback, TrainingArguments
        from transformers.trainer_callback import ExportableState
        from trl import DPOTrainer, SFTTrainer
    except ImportError as exc:  # pragma: no cover
        raise SeamError(
            f"the TRL adapter needs the optional 'trl' extra: pip install "
            f"'actuator[trl]' ({exc})"
        ) from exc

    # (1) The control point. on_step_end must exist and take (args, state, control).
    if not hasattr(TrainerCallback, "on_step_end"):
        raise SeamError(
            "TrainerCallback has no on_step_end; that event *is* Actuator's control "
            "point on this host (it is the only hook guaranteed to fire exactly once "
            "per optimizer step)."
        )

    # (2) The loss seam the anchor tier overrides.
    for trainer in (DPOTrainer, SFTTrainer):
        try:
            sig = inspect.signature(trainer.compute_loss)
        except (AttributeError, ValueError) as exc:
            raise SeamError(f"{trainer.__name__} has no inspectable compute_loss") from exc
        missing = {"model", "inputs"} - set(sig.parameters)
        if missing:
            raise SeamError(
                f"{trainer.__name__}.compute_loss{sig} is missing {sorted(missing)}. "
                f"The anchor tier folds lambda*L_anchor into the tensor this method "
                f"returns, which is what keeps it to a single backward."
            )

    # (3) Controller state rides trainer_state.json through this contract.
    for method in ("state", "from_state"):
        if not hasattr(ExportableState, method):
            raise SeamError(
                f"ExportableState has no {method}(); controller state rides "
                f"trainer_state.json through exactly this contract."
            )

    # (4) The flag whose default silently drops controller state.
    if "restore_callback_states_from_checkpoint" not in TrainingArguments.__dataclass_fields__:
        raise SeamError(
            "TrainingArguments has no restore_callback_states_from_checkpoint. The "
            "adapter forces it on because its default is False, which silently drops "
            "controller state on resume."
        )


LOAD_HOOKS = (
    ("core_model_loading", "set_param_for_module", ("model", "target_name", "param_value")),
    ("modeling_utils", "caching_allocator_warmup", ("model", "expanded_device_map", "hf_quantizer")),
)
"""``(transformers module, function, its leading parameters)`` for each load-time surface the
module docstring names, in the order :func:`load_hooks` returns them."""


def load_hooks() -> tuple[Callable[..., Any], ...]:
    """The functions :data:`LOAD_HOOKS` names, each checked to exist with the parameters it had at
    the pin and returned as transformers holds it, for a caller that replaces it for one load and
    puts it back. A :class:`SeamError` names the one that is gone or changed."""
    import importlib

    found = []
    for module_name, name, leading in LOAD_HOOKS:
        module = importlib.import_module(f"transformers.{module_name}")
        function = getattr(module, name, None)
        try:
            parameters = tuple(inspect.signature(function).parameters)[: len(leading)]
        except (TypeError, ValueError):
            parameters = ()
        if parameters != leading:
            raise SeamError(
                f"transformers.{module_name}.{name} is gone or no longer takes {leading}, and the "
                f"4-bit load of a model's expert parameters replaces it for that load. Re-verify "
                f"the seam against the installed transformers. Nothing was loaded."
            )
        found.append(function)
    return tuple(found)


def check_seams(*, strict: bool | None = None) -> SeamReport:
    """Verify versions and seams. Raises loudly; returns a report when it passes."""
    if strict is None:
        strict = os.environ.get(OVERRIDE_ENV, "") not in ("1", "true", "yes")
    versions, drifted = _check_versions(strict)
    _check_structure()
    return SeamReport(
        versions=versions,
        pinned={k: f"{v[0]}.{v[1]}.x" for k, v in PINNED_MINORS.items()},
        drifted=drifted,
        ok=not drifted,
    )

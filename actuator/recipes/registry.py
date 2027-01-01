"""Every block Actuator knows, read from ``blocks.json``, and the function that runs each one.

Standard library only, so anything may import it.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ArtifactKind = Literal[
    "adapter",
    "lora_gguf",
    "merged",
    "gguf",
    "mlx",
    "vllm",
    "torchao",
    "harness_patch",
    "qualified_split",
    "quarantine_report",
    "synthesized_tasks",
    "acl_filtered_dataset",
    "company_brain_dataset",
    "sparse_profile",
    "heldout_data",
    "traces",
    "decision_bundle",
    "router_bundle",
    "cartridge_bundle",
    "reward_head_bundle",
    "serving_kit",
    "bundle",
    "verdict",
]
STAGE_LABELS: dict[str, str] = {
    "pre_flight": "Check the environment and choose examples",
    "env_rollout": "Try tasks in the environment",
    "core_train": "Train",
    "surgery": "Edit the model's behaviour directly",
    "merge_adapter": "Merge the adapter into the model",
    "pre_ptq": "Prepare the weights for compression",
    "export_quant": "Export and compress",
    "verify_audit": "Judge the result",
}
STAGE_ORDER: tuple[str, ...] = tuple(STAGE_LABELS)
# Steps of one place where the second needs what the first leaves.
FIRST_THEN: tuple[tuple[str, str], ...] = (
    ("task_synth", "verifier_hygiene"),
    ("task_synth", "qualify"),
    ("verifier_hygiene", "qualify"),
    ("trace_repair", "trace_sft"),
)
GGUF_KV_DTYPES: frozenset[str] = frozenset(
    {"f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"}
)
VLLM_KV_DTYPES: frozenset[str] = frozenset({"f16", "bf16", "fp8"})
MLX_KV_DTYPES: frozenset[str] = frozenset({"4", "8"})


@dataclass(frozen=True)
class BlockDef:
    """One block: what it needs, takes and leaves, where it runs, and how Studio shows it.

    ``kind`` is its name everywhere, ``aliases`` the other names people give it. ``place`` is where
    every recipe has it: the number of its stage, and a letter where a stage has parts that follow
    each other. ``order_rank`` sorts the blocks of one place. ``unshipped`` says what to use
    instead of a step that this release does not have.

    What a check asks: ``accepts`` are the kinds of model it works on, ``takes`` the inputs a step
    reads and ``needs`` those of which it must have one. ``engines`` train it beside Actuator's and
    TRL's, ``from_adapter`` says it can go on from an earlier adapter, ``one_gpu`` that it trains on
    one. ``own_loop`` marks a method without control hooks and the strict check, ``frozen_model`` one
    that trains a head and leaves the model alone.

    ``rules`` is the function of the module that does its work, as ``module:function``, which says
    what of a request that module cannot do.

    ``options`` are the classes its options stand in, as ``module:class``.

    ``shows`` are the options Studio offers first, each with the value a new step starts with.
    """

    kind: str
    place: str
    summary: str
    rules: str = ""
    options: tuple[str, ...] = ()
    title: str = ""
    studio_summary: str = ""
    aliases: tuple[str, ...] = ()
    accepts: frozenset[str] = frozenset()
    takes: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    engines: frozenset[str] = frozenset()
    from_adapter: bool = False
    devices: frozenset[str] = frozenset()
    one_gpu: bool = False
    own_loop: bool = False
    frozen_model: bool = False
    requires_unblocked_gate: bool = True
    runnable: bool = False
    trains: bool = False
    eval_only: bool = False
    agent_tasks: bool = False
    unshipped: str = ""
    shows: Mapping[str, Any] = field(default_factory=dict)
    inputs_hint: tuple[str, ...] = ()
    outputs_hint: tuple[str, ...] = ()
    cuda_gpus: int = 0
    sort_key: int = 999
    order_rank: int = 50

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> BlockDef:
        known = {key: tuple(v) if isinstance(v, list) else v for key, v in record.items()}
        for key in {"accepts", "devices", "engines"} & known.keys():
            known[key] = frozenset(known[key])
        known.setdefault("title", known["kind"].replace("_", " ").title())
        known.setdefault("requires_unblocked_gate", known["place"][0] not in "017")
        return cls(**known)

    @property
    def is_step(self) -> bool:
        """Whether a ``steps:`` recipe can name it."""
        return self.runnable or bool(self.unshipped)

    @property
    def scoped(self) -> bool:
        """Whether what it makes may be read by the people its access scope names only."""
        made_of_tasks = ("kernel_opt", "qualify", "task_synth", "verifier_hygiene")
        return self.is_step and not (self.eval_only or self.unshipped or self.kind in made_of_tasks)

    @property
    def stage(self) -> int:
        return int(self.place[0])

    @property
    def order(self) -> tuple[str, int]:
        return self.place, self.order_rank


_ALL = tuple(
    map(BlockDef.from_record, json.loads(Path(__file__).with_name("blocks.json").read_bytes()))
)
BLOCKS: dict[str, BlockDef] = {block.kind: block for block in _ALL}
STEP_BLOCKS: dict[str, BlockDef] = {kind: block for kind, block in BLOCKS.items() if block.is_step}
_ALIASES: dict[str, str] = {name: block.kind for block in _ALL for name in block.aliases}


def find_block(name: Any) -> BlockDef | None:
    """The block of this name, however it is written."""
    said = str(name or "").strip().lower().replace("-", "_")
    return BLOCKS.get(_ALIASES.get(said, said))


def load(named: str) -> Callable[..., Any]:
    """The function that ``module:function`` names."""
    module, _, name = named.partition(":")
    return getattr(importlib.import_module(module), name)


_EXECUTORS: dict[str, Callable[..., Any] | str] = {}


def register_block(kind: str, executor: Callable[..., Any] | str, *, replace: bool = False) -> None:
    """Name the function that runs ``kind``, as itself or as ``module:attr`` to import on first use."""
    if kind in _EXECUTORS and not replace:
        raise ValueError(f"block executor for {kind!r} is already registered")
    _EXECUTORS[kind] = executor


def get_block_executor(kind: str) -> Callable[..., Any]:
    if kind not in _EXECUTORS:
        raise KeyError(f"no block executor registered for {kind!r}")
    entry = _EXECUTORS[kind]
    if isinstance(entry, str):
        entry = _EXECUTORS[kind] = load(entry)
    return entry

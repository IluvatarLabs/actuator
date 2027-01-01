"""Actuator: fine-tune a language model on your own data and find out whether it got better."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

DISTRIBUTION = "actuator-train"
if os.environ.get("ACTUATOR_OFFLINE", "").strip().upper() in ("1", "ON", "YES", "TRUE"):
    os.environ["HF_HUB_OFFLINE"] = "1"
_EXPORTS = {
    "cli.sdk": (
        "train",
        "run",
        "evaluate",
        "export",
        "run_pipeline",
        "convert",
        "merge",
        "abliterate",
        "steer",
        "check_compatibility",
    ),
    "cli.compress": ("compress_rotate", "compress_prune", "compress_gguf"),
    "control": ("ControlConfig", "attach_control"),
    "adapters.inference.kv_cache": ("CompressedKVCache",),
    "adapters.sparse_attn": ("SparseAttentionConfig", "scoped_sparse_attention"),
    "adapters.trl.fastpath.moe": ("patch_chunked_moe_mlp", "unpatch_chunked_moe_mlp"),
    "eval.providers": ("detect_local_clis",),
    "recipes.stages": ("parse_pipeline_recipe",),
    "harness.traces": ("load_traces",),
    "harness.skillopt_sleep": ("run_skillopt_sleep",),
    "probes.group_judge": ("group_judge_reward",),
    "harness.task_synth": ("synthesize_tasks", "verify_synthesized_task"),
    "company_brain": (
        "company_brain_consolidate",
        "company_brain_ingest",
        "company_brain_query",
        "company_brain_revoke",
    ),
    "recipes.plan": ("plan_recipe",),
    "actuators.export": ("export_kernel_kit",),
    "adapters.specialist.cartridge": ("load_cartridge_prefix",),
    "compress.soft_prompt": ("compose_soft_prompts",),
    "adapters.specialist.reward_head": ("open_reward_head",),
    "kernels.mlx_backend": ("verify_mlx_kernel",),
    "adapters.trl.antidoom": ("detect_doom_loop", "build_antidoom_pairs"),
    "probes.abstention": ("GracefulRewardWrapper",),
    "adapters.specialist.runtime": ("ContractMismatch", "IntegrityError"),
}
_RENAMED = {
    "eval": ("cli.sdk", "evaluate"),
    "compress": ("cli.compress", "compress_gguf"),
    "_compress_sdk": ("cli.compress", "compress_gguf"),
    "repair_traces": ("harness.trace_repair", "build_trace_repair_dataset"),
    "diff": ("diff.run", "run_diff"),
    "compress_recover": ("compress.eora", "recover_eora"),
    "adapt_vocab": ("compress.vocab_adapt", "adapt_tokenizer"),
    "load_cartridge": ("adapters.specialist.cartridge", "load_cartridge_prefix"),
    "decision": ("adapters.specialist.runtime", "open_decision"),
    "router": ("adapters.specialist.runtime", "open_router"),
}
_LAZY = {name: (mod, name) for mod, names in _EXPORTS.items() for name in names} | _RENAMED
__all__ = sorted(
    {"ExportResult", "RunResult", "Verdict", "__version__"}
    | {name for name in _LAZY if not name.startswith("_")}
)
_STATUS_MAP = {
    "certified": "held",
    "indeterminate": "inconclusive",
    "inconclusive": "inconclusive",
    "not_applicable": "not_evaluated",
}


def _derive_verdict_status(gate: Mapping[str, Any], checks: Sequence[Mapping[str, Any]]) -> str:
    raw = str(gate.get("status") or "").lower()
    if raw == "generation_warning":
        return "generation_warning"
    if raw in ("blocked", "regressed") or any(c.get("verdict") == "regressed" for c in checks):
        return "regressed"
    if any(c.get("verdict") == "generation_warning" for c in checks):
        return "generation_warning"
    if any(c.get("improved") for c in checks):
        return "improved"
    return _STATUS_MAP.get(raw, raw or "not_evaluated")


@dataclass(frozen=True)
class Verdict:
    status: str
    certified: bool = False
    blocks_export: bool = False
    summary: str = ""
    samples: tuple[dict[str, Any], ...] = ()
    checks: tuple[dict[str, Any], ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_receipt(cls, receipt: Mapping[str, Any] | None) -> Verdict:
        if not receipt:
            return cls(status="not_evaluated", summary="No evaluation receipt recorded.")
        gate = dict(receipt.get("ship_gate") or {})
        checks = tuple(dict(c) for c in (gate.get("checks") or ()))
        examples = (receipt.get("heldout") or {}).get("examples") or ()
        return cls(
            status=str(gate.get("verdict") or _derive_verdict_status(gate, checks)),
            certified=bool(gate.get("certified", False)),
            blocks_export=bool(gate.get("blocks_export", False)),
            summary=str(gate.get("reason") or ""),
            samples=tuple(dict(row) for row in examples if isinstance(row, Mapping)),
            checks=checks,
            raw=gate,
        )


@dataclass(frozen=True)
class ExportResult:
    path: Path
    format: str
    files: tuple[str, ...] = ()
    digest: str | None = None
    exit_code: int = 0


@dataclass
class RunResult:
    out_dir: Path
    exit_code: int
    verdict: Verdict
    artifact: Path | None = None
    recipe: str | None = None
    receipt: dict[str, Any] | None = None

    def explain(self) -> dict[str, Any]:
        from actuator.audit import narrate

        return narrate.compile_brief(self.out_dir).as_dict()

    def chat(
        self, prompt: str | Sequence[Mapping[str, Any]], **kwargs: Any
    ) -> str | dict[str, Any]:
        from actuator.cli.sdk import chat_with_run

        return chat_with_run(self, prompt, **kwargs)

    def export(self, *, out: str | Path, **options: Any) -> ExportResult:
        from actuator.cli.sdk import export as export_fn, find_artifact
        from actuator.errors import ActuatorRefusal

        artifact = self.artifact or find_artifact(self.out_dir, self.receipt)
        if artifact is None:
            raise ActuatorRefusal(f"No exportable model directory found under {self.out_dir}.")
        return export_fn(artifact, out=out, **options)


def source_project() -> dict[str, Any]:
    import tomllib

    try:
        found = (
            tomllib.loads(
                (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text("utf-8")
            ).get("project")
            or {}
        )
    except (OSError, ValueError):
        return {}
    return found if found.get("name") == DISTRIBUTION else {}


def version() -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version(DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return source_project().get("version")


def __getattr__(name: str) -> Any:
    if name == "__version__":
        return version() or "unknown"
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'actuator' has no attribute {name!r}")
    return getattr(importlib.import_module(f"actuator.{target[0]}"), target[1])


class _CallablePackage(ModuleType):
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return __getattr__(self.__name__.rpartition(".")[2])(*args, **kwargs)


class _Actuator(ModuleType):
    def __setattr__(self, name: str, value: Any) -> None:
        if name in _LAZY and type(value) is ModuleType:
            value.__class__ = _CallablePackage
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Actuator

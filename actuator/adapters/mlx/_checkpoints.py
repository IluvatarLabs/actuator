"""MLX rolling checkpoint promotion, pruning, and fail-closed resume validation."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json

if TYPE_CHECKING:
    from actuator.recipes.schema import ApplianceRecipe

_CHECKPOINT_DIR = re.compile(r"^checkpoint-(\d+)$")
_MLX_CKPT_FILE = re.compile(r"^(\d+)_adapters\.safetensors$")
_OPTIM_MAP: dict[str, str] = {
    "adamw": "adamw",
    "adamw_torch": "adamw",
    "adamw_torch_fused": "adamw",
    "adamw_hf": "adamw",
    "paged_adamw_8bit": "adamw",
    "adamw_bnb_8bit": "adamw",
    "paged_adamw_32bit": "adamw",
    "sgd": "sgd",
    "adafactor": "adafactor",
}


def _valid_safetensors(path: Path) -> bool:
    """Return True when ``path`` is a complete, readable safetensors file with >= 1 tensor."""
    from actuator.recipes.pipeline import safetensors_tensors

    return bool(safetensors_tensors(path, longest_header=None))


def _prune_checkpoints(checkpoints_dir: Path, limit: int | None) -> None:
    if not isinstance(limit, int) or limit < 1 or not checkpoints_dir.is_dir():
        return
    found = [
        (int(m.group(1)), c)
        for c in checkpoints_dir.iterdir()
        if c.is_dir() and (m := _CHECKPOINT_DIR.match(c.name))
    ]
    found.sort(key=lambda item: item[0])
    for _step, stale in found[:-limit]:
        shutil.rmtree(stale, ignore_errors=True)


def _promote_checkpoint(
    adapter_file: Path,
    adapter_config: Path | None,
    checkpoints_dir: Path,
    *,
    step: int,
    max_steps: int,
    iteration: int,
    kind: str,
    **opts: Any,
) -> Path:
    """Atomically materialize ``<checkpoints_dir>/checkpoint-<step>/``."""
    model_spec = opts.get("model_spec")
    optimizer_name = opts.get("optimizer_name")
    optimizer_state: Path | None = opts.get("optimizer_state")
    save_total_limit = opts.get("save_total_limit")
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoints_dir / f"checkpoint-{step}"
    staging = checkpoints_dir / f".checkpoint-{step}.tmp.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(adapter_file, staging / "adapters.safetensors")
        if adapter_config is not None and adapter_config.is_file():
            try:
                cfg_data = json.loads(adapter_config.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cfg_data = None
            if isinstance(cfg_data, dict):
                if model_spec:
                    cfg_data["model"] = model_spec
                atomic_write_json(staging / "adapter_config.json", cfg_data)
            else:
                shutil.copy2(adapter_config, staging / "adapter_config.json")
        opt_name = None
        if (
            optimizer_state is not None
            and optimizer_state.is_file()
            and _valid_safetensors(optimizer_state)
        ):
            shutil.copy2(optimizer_state, staging / "optimizer.safetensors")
            opt_name = "optimizer.safetensors"
        state: dict[str, Any] = {
            "global_step": step,
            "max_steps": max_steps,
            "iteration": iteration,
            "engine": "mlx",
            "method": kind,
            "adapter_file": "adapters.safetensors",
            **({"model": model_spec} if model_spec else {}),
            **({"optimizer": optimizer_name} if optimizer_name else {}),
            **({"optimizer_state_file": opt_name} if opt_name else {}),
        }
        atomic_write_json(staging / "trainer_state.json", state)
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    _prune_checkpoints(checkpoints_dir, save_total_limit)
    return target


def _collect_scratch_checkpoints(
    adapters_dir: Path,
    checkpoints_dir: Path,
    *,
    accumulate: int,
    step_offset: int,
    max_steps: int,
    kind: str,
    save_total_limit: int | None,
    promoted: set[int],
    **opts: Any,
) -> list[Path]:
    """Promote completed ``{iter:07d}_adapters.safetensors`` files into ``checkpoints_dir``."""
    if not adapters_dir.is_dir():
        return []
    iter_offset = opts.get("iter_offset")
    max_ready_iter = opts.get("max_ready_iter")
    cands = sorted(
        (int(m.group(1)), c)
        for c in adapters_dir.iterdir()
        if c.is_file()
        and (m := _MLX_CKPT_FILE.match(c.name))
        and int(m.group(1)) not in promoted
        and (max_ready_iter is None or int(m.group(1)) < max_ready_iter)
    )
    written: list[Path] = []
    adapter_cfg = adapters_dir / "adapter_config.json"
    base_iter = step_offset * max(1, accumulate) if iter_offset is None else int(iter_offset)
    for it, fpath in cands:
        if not _valid_safetensors(fpath):
            continue
        opt_scratch = adapters_dir / f"{it:07d}_optimizer.safetensors"
        step = step_offset + max(1, it // max(1, accumulate))
        written.append(
            _promote_checkpoint(
                fpath,
                adapter_cfg if adapter_cfg.is_file() else None,
                checkpoints_dir,
                step=step,
                max_steps=max_steps,
                iteration=base_iter + it,
                kind=kind,
                model_spec=opts.get("model_spec"),
                optimizer_name=opts.get("optimizer_name"),
                optimizer_state=opt_scratch if opt_scratch.is_file() else None,
                save_total_limit=save_total_limit,
            )
        )
        promoted.add(it)
        for scratch_file in (fpath, opt_scratch):
            scratch_file.unlink(missing_ok=True)
    return written


def _is_hex40(value: str | None) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 40
        and all(c in "0123456789abcdefABCDEF" for c in value)
    )


def _snapshot_commit_from_file(path_str: str | Path) -> str | None:
    snap_dir = Path(path_str).parent
    commit = snap_dir.name
    return (
        commit if ((snap_dir.parent.name == "snapshots" and commit) or _is_hex40(commit)) else None
    )


def _resolved_model_spec(declared: str, snapshot: Path) -> tuple[str, str | None]:
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(declared)
    if Path(source).expanduser().exists():
        return declared, None
    commit = snapshot.name
    if (snapshot.parent.name == "snapshots" and commit) or _is_hex40(commit):
        return f"{source}@{commit}", commit
    return (f"{source}@{revision}", revision) if revision else (source, None)


def _resolve_hub_revision(
    repo_id: str, revision: str | None, *, read_hub: bool = False
) -> str | None:
    if _is_hex40(revision):
        return revision
    try:
        from huggingface_hub import hf_hub_download, is_offline_mode, try_to_load_from_cache
    except ImportError:
        return revision
    if read_hub and not is_offline_mode():
        try:
            commit = _snapshot_commit_from_file(
                hf_hub_download(repo_id, "config.json", revision=revision)
            )
            if commit:
                return commit
        except OSError:
            commit = None
    try:
        cached = try_to_load_from_cache(repo_id, "config.json", revision=revision)
    except OSError:
        cached = None
    if isinstance(cached, str):
        commit = _snapshot_commit_from_file(cached)
        if commit:
            return commit
    return revision


def _same_resolved_path(a: Path, b: Path) -> bool:
    if not a.exists():
        return False
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def _models_compatible(
    saved: str, recipe_model: str, *, model_snapshot: Path | None = None, read_hub: bool = False
) -> bool:
    """Return True only when checkpoint base-model identity matches the resolved current snapshot."""
    from actuator.recipes.schema import hub_source

    s_txt = str(saved).strip()
    r_txt = str(recipe_model).strip()
    if not s_txt or not r_txt:
        return False
    try:
        s_src, s_rev = hub_source(s_txt)
    except ValueError:
        s_src = s_txt
        s_rev = None
    try:
        r_src, r_rev = hub_source(r_txt)
    except ValueError:
        r_src = r_txt
        r_rev = None
    s_path = Path(s_src).expanduser()
    r_path = Path(r_src).expanduser()
    if r_path.exists():
        return (
            s_txt == r_txt
            or _same_resolved_path(s_path, r_path)
            or (model_snapshot is not None and _same_resolved_path(s_path, model_snapshot))
        )
    if model_snapshot is not None and _same_resolved_path(s_path, model_snapshot):
        return True
    cur_rev = (
        _resolved_model_spec(r_txt, model_snapshot)[1]
        if model_snapshot is not None
        else _resolve_hub_revision(r_src, r_rev, read_hub=read_hub)
    )
    s_repo = s_src
    s_commit = s_rev
    cache_tag = f"models--{r_src.replace('/', '--')}"
    parts = s_path.parts
    for idx, part in enumerate(parts):
        if part == cache_tag and idx + 2 < len(parts) and parts[idx + 1] == "snapshots":
            s_repo = r_src
            s_commit = parts[idx + 2]
            break
    return s_repo == r_src and s_commit is not None and cur_rev is not None and s_commit == cur_rev


def _validate_resume_lora(
    path: Path, cfg_path: Path, adapter_cfg: dict[str, Any], recipe: ApplianceRecipe
) -> None:
    lora_params = adapter_cfg.get("lora_parameters")
    if not isinstance(lora_params, dict):
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {cfg_path} is missing lora_parameters. "
                "Nothing was trained."
            )
        )
    lora = recipe.lora
    if lora is None:
        raise ActuatorRefusal(
            (
                "training.resume_from_checkpoint: the Mac engine requires a lora: block "
                "matching the saved checkpoint. Nothing was trained."
            )
        )
    ckpt_rank = lora_params.get("rank")
    if isinstance(ckpt_rank, bool) or ckpt_rank != lora.r:
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} was trained with lora.r="
                f"{ckpt_rank!r}, which does not match lora.r={lora.r}. Nothing was trained."
            )
        )
    expected_scale = lora.alpha / lora.r
    ckpt_scale = lora_params.get("scale")
    if (
        isinstance(ckpt_scale, bool)
        or not isinstance(ckpt_scale, (int, float))
        or not math.isclose(float(ckpt_scale), expected_scale, rel_tol=1e-6, abs_tol=1e-9)
    ):
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} LoRA scale {ckpt_scale!r} does not "
                f"match {expected_scale:g} (alpha={lora.alpha}, r={lora.r}). Nothing was "
                "trained."
            )
        )
    if lora_params.get("keys") is not None:
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} targeted explicit MLX LoRA keys ("
                f"{lora_params['keys']!r}), not all-linear targets. Nothing was trained."
            )
        )
    ckpt_layers = adapter_cfg.get("num_layers")
    if ckpt_layers is not None and (isinstance(ckpt_layers, bool) or ckpt_layers != -1):
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} adapted num_layers={ckpt_layers!r}, "
                "not all-layer LoRA (-1). Nothing was trained."
            )
        )
    ft = adapter_cfg.get("fine_tune_type")
    if ft is not None and ft != "lora":
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} has fine_tune_type={ft!r}, not "
                "'lora'. Nothing was trained."
            )
        )


def _resolve_resume_checkpoint(
    resume: Any,
    *,
    recipe: ApplianceRecipe,
    accumulate: int,
    model_snapshot: Path | None = None,
    model_spec_override: str | None = None,
    read_hub: bool = False,
) -> tuple[str | None, int, int, Path | None]:
    """Validate and resolve ``training.resume_from_checkpoint`` to ``(adapter_file, step, iter, opt_file)``."""
    if not resume or resume is True:
        return None, 0, 0, None
    path = Path(str(resume)).expanduser()
    if path.is_file():
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} is a bare file, not an MLX "
                "checkpoint directory. Name a complete checkpoint-<step> folder. Nothing was "
                "trained."
            )
        )
    if not path.is_dir():
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} does not exist or is not a "
                "checkpoint directory. Nothing was trained."
            )
        )
    resolved = path.resolve()
    state_p = resolved / "trainer_state.json"
    cfg_p = resolved / "adapter_config.json"
    if not state_p.is_file():
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} is incomplete (missing "
                "trainer_state.json). Nothing was trained."
            )
        )
    try:
        state = json.loads(state_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} has an unreadable "
                f"trainer_state.json ({exc}). Nothing was trained."
            )
        ) from None
    if not isinstance(state, dict) or state.get("engine") != "mlx":
        found = state.get("engine") if isinstance(state, dict) else "malformed"
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} was saved by engine {found!r}, not "
                "'mlx'. Nothing was trained."
            )
        )
    adapter_name = str(state.get("adapter_file") or "adapters.safetensors")
    cand = (resolved / adapter_name).resolve()
    if not cand.is_relative_to(resolved) or not cand.is_file() or not _valid_safetensors(cand):
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} is missing or has invalid "
                f"{adapter_name}. Nothing was trained."
            )
        )
    if not cfg_p.is_file():
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} is missing adapter_config.json. "
                "Nothing was trained."
            )
        )
    try:
        adapter_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {cfg_p} is unreadable ({exc}). Nothing was trained."
        ) from None
    if not isinstance(adapter_cfg, dict) or "peft_type" in adapter_cfg:
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {cfg_p} is not an MLX adapter_config.json. "
                "Nothing was trained."
            )
        )
    _validate_resume_lora(path, cfg_p, adapter_cfg, recipe)

    saved_model = state.get("model") or adapter_cfg.get("model")
    if not isinstance(saved_model, str) or not saved_model.strip():
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} records no base model, so "
                "compatibility cannot be verified. Nothing was trained."
            )
        )
    eff_model = (
        model_spec_override
        or (
            (recipe.original_sources.get("model") or {}).get("effective")
            if getattr(recipe, "original_sources", None)
            else None
        )
        or recipe.model
    )
    if not _models_compatible(
        saved_model, eff_model, model_snapshot=model_snapshot, read_hub=read_hub
    ):
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} base model {saved_model!r} does not "
                f"match resolved model {eff_model!r}. Pin model: {saved_model!r} or start "
                "fresh. Nothing was trained."
            )
        )
    raw_step = state.get("global_step")
    raw_iter = state.get("iteration")
    if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 0:
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} has invalid global_step ("
                f"{raw_step!r}). Nothing was trained."
            )
        )
    if raw_iter is None:
        iteration = raw_step * max(1, accumulate)
    elif isinstance(raw_iter, bool) or not isinstance(raw_iter, int) or raw_iter < 0:
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {path} has invalid iteration ({raw_iter!r}"
                "). Nothing was trained."
            )
        )
    else:
        iteration = raw_iter
    opt_path = None
    opt_name = state.get("optimizer_state_file")
    exp_optim = _OPTIM_MAP.get(recipe.trainer_settings.optim or "adamw", "adamw")
    if isinstance(opt_name, str) and opt_name and state.get("optimizer") in (None, exp_optim):
        oc = (resolved / opt_name).resolve()
        if oc.is_relative_to(resolved) and oc.is_file() and _valid_safetensors(oc):
            opt_path = oc
    return str(cand), raw_step, iteration, opt_path

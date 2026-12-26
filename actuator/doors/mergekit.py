"""Model merging through mergekit, imported unmodified from the ``[merge]`` extra."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command

__all__ = ["DENSITY", "OPTIONS", "merge", "merge_onto"]

DENSITY = [1.0, 0.7, 0.1]
OPTIONS: dict[str, Any] = {"device": "auto", "random_seed": 0}


def _mergekit() -> tuple[Any, Any, Any]:
    try:
        from mergekit.config import MergeConfiguration
        from mergekit.merge import MergeOptions, run_merge
    except ModuleNotFoundError as exc:
        cmd = install_command("merge")
        raise ActuatorRefusal(
            f"Merging needs mergekit ({exc.name}): run {cmd}.",
            code="addon_missing",
            facts={"addon": "merge"},
            remedies=({"addon": "merge"}, {"command": cmd}),
        ) from exc
    return MergeConfiguration, MergeOptions, run_merge


def _ref(model: str | Path) -> dict[str, Any]:
    from actuator.recipes.schema import hub_source

    path, rev = hub_source(str(model))
    local = Path(path).expanduser()
    return {
        "model": {
            "path": str(local.resolve()) if rev is None and local.exists() else path,
            "revision": rev,
        }
    }


def merge_onto(
    original_dir: str | Path,
    trained_dir: str | Path,
    out_dir: str | Path,
    *,
    method: str,
    weight: float,
    trained_tokenizer: bool = False,
) -> Path:
    from mergekit.io.tasks import LoaderCache

    MergeConfiguration, MergeOptions, run_merge = _mergekit()
    orig = _ref(original_dir)
    tr = _ref(trained_dir)
    if method == "linear":
        models = [
            {"model": orig, "parameters": {"weight": 1.0 - weight}},
            {"model": tr, "parameters": {"weight": weight}},
        ]
        params: dict[str, Any] | None = None
    elif method == "slerp":
        models = [{"model": orig}, {"model": tr}]
        params = {"t": weight}
    else:
        models = [
            {"model": orig},
            {"model": tr, "parameters": {"weight": weight, "density": DENSITY}},
        ]
        params = {"normalize": False}
    cfg = MergeConfiguration.model_validate(
        {
            "merge_method": method,
            "base_model": orig,
            "models": models,
            "parameters": params,
            "tokenizer": {"source": tr} if trained_tokenizer else None,
        }
    )
    _run(run_merge, MergeOptions, cfg, out_dir)
    LoaderCache().flush_all()
    if trained_tokenizer:
        tr_cfg = json.loads((Path(trained_dir) / "config.json").read_text("utf-8"))
        out_p = Path(out_dir) / "config.json"
        ids = {
            k: tr_cfg[k] for k in ("bos_token_id", "eos_token_id", "pad_token_id") if k in tr_cfg
        }
        merged_cfg = json.loads(out_p.read_text("utf-8")) | ids
        out_p.write_text(json.dumps(merged_cfg, indent=2, sort_keys=True) + "\n", "utf-8")
        gen = Path(trained_dir) / "generation_config.json"
        if gen.is_file():
            shutil.copyfile(gen, Path(out_dir) / "generation_config.json")
    return Path(out_dir)


def merge(config_file: Path, out_dir: Path) -> list[str]:
    import yaml

    MergeConfiguration, MergeOptions, run_merge = _mergekit()
    src = config_file.read_text("utf-8")
    try:
        cfg = MergeConfiguration.model_validate(yaml.safe_load(src))
    except (yaml.YAMLError, ValueError, RuntimeError) as exc:
        raise ActuatorRefusal(f"{config_file} is not a valid mergekit config: {exc}.") from exc
    inputs = sorted({str(m) for m in cfg.referenced_models()})
    print(f"  merging {len(inputs)} models with mergekit into {out_dir}", flush=True)
    _run(run_merge, MergeOptions, cfg, out_dir, config_source=src)
    return inputs


def _run(run_merge: Any, options: Any, cfg: Any, out_dir: Path | str, **given: Any) -> None:
    try:
        run_merge(cfg, str(out_dir), options=options(**OPTIONS), **given)
    except (ValueError, RuntimeError) as exc:
        why = str(exc)
        if "--allow-crimes" in why:  # mergekit's word for models of different architectures
            why = "the models have different architectures, which mergekit does not merge"
        raise ActuatorRefusal(f"mergekit stopped: {why}.") from exc

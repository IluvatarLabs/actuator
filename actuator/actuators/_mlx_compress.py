"""Quantizing for Apple Silicon with mlx-lm's own programs, each run in a process of its own."""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.io.checkpoints import read_safetensors_header
from actuator.recipes.contracts import (
    MLX_AWQ_MODEL_TYPES,
    MLX_FIXED_MODES,
    MLX_QUANT_PREDICATES,
    CompatFinding,
    refuse,
)
from actuator.recipes.schema.fields import Number, option
from actuator.recipes.schema.options import NUMERIC, one_of
from actuator.recipes.traits import _is_offline, _read_json_dict

_OWN_TEXT = ("awq", "dynamic-quant", "gptq")
_MIXES = ("convert", "dwq")
_BITS = (2, 3, 4, 5, 6, 8)
_GPTQ_BITS = (2, 4, 8)
_GROUP = 64
_CALIBRATION_CACHE = Path.home() / ".cache" / "mlx-lm" / "calibration_v5.txt"
_SEED = 123


@dataclass(frozen=True)
class MlxOptions:
    mlx_method: Annotated[
        one_of("awq", "convert", "dwq", "dynamic-quant", "gptq"),
        option("How it is quantized.", was=("method",)),
    ] = "convert"
    q_bits: Annotated[Annotated[Literal[_BITS], NUMERIC] | None, option("Bits.", was=("bits",))] = (
        None
    )
    q_mode: Annotated[one_of("affine", *MLX_FIXED_MODES), option("Number format.")] = "affine"
    q_group_size: Annotated[
        Literal[32, 64, 128] | None, option("Weights that share one scale.")
    ] = None
    quant_predicate: Annotated[
        one_of(*MLX_QUANT_PREDICATES) | None, option("A mix of bits by layer.")
    ] = None
    target_bpw: Annotated[Number | None, option("Bits for each weight, on average.")] = None
    awq_cached: Annotated[bool, option("The text AWQ reads is on this computer.")] = False

    @property
    def quantizes(self) -> bool:
        plain = self.q_mode == "affine" and self.quant_predicate is None
        return self.q_bits is not None or self.mlx_method != "convert" or not plain


def affine_effective_bpw(bits: int, group_size: int = _GROUP) -> float:
    return bits + 32.0 / group_size


def dynamic_quant_bpw_bounds(group_size: int | None = None) -> tuple[float, float]:
    group = group_size or _GROUP
    return affine_effective_bpw(_BITS[0], group), affine_effective_bpw(_BITS[-1], group)


def problems(step: Any) -> Iterator[CompatFinding]:
    """What mlx-lm cannot write: which of its options go together, and which models it knows."""
    from actuator.adapters.mlx import mlx_lm_reads

    o = step.options
    model = step.model
    method = o.mlx_method
    bits = o.q_bits
    named = f"`mlx_method: {method}`"
    fixed = MLX_FIXED_MODES.get(o.q_mode)
    if (fixed and method != "convert") or (o.quant_predicate and (fixed or method not in _MIXES)):
        what = named if method != "convert" else f"`quant_predicate: {o.quant_predicate}`"
        yield refuse(
            "mlx_method_requires_affine",
            f"{what} does not go with `q_mode: {o.q_mode}`"
            f"{f' and {named}' if o.quant_predicate else ''}: mlx-lm learns and mixes bits in "
            "`affine` weights only, and mixes them by `convert` or `dwq`.",
            "Set `q_mode: affine`, or `mlx_method: convert` without `quant_predicate`.",
        )
    if fixed and (o.q_group_size or fixed[0], bits or fixed[1]) != fixed:
        yield refuse(
            "mlx_mode_fixed_params",
            f"`q_mode: {o.q_mode}` always has {fixed[1]} bits in groups of {fixed[0]}.",
            "Remove `q_bits` and `q_group_size`.",
        )
    if method in _OWN_TEXT and o.calibration_data:
        yield refuse(
            "mlx_method_has_own_rows",
            f"{named} calibrates on a text of its own and reads no `calibration_data`.",
            "Remove `calibration_data`, or set `mlx_method: dwq`, which learns from yours.",
        )
    if (
        method in _OWN_TEXT
        and _is_offline()
        and (not o.awq_cached if method == "awq" else not _CALIBRATION_CACHE.is_file())
    ):
        yield refuse(
            "offline_missing",
            f"{named} downloads the text it calibrates on, and this computer works offline.",
            "Go online (unset `HF_HUB_OFFLINE`), or set `mlx_method: dwq` with `calibration_data`.",
        )
    if method == "dynamic-quant":
        group = o.q_group_size or _GROUP
        least, most = dynamic_quant_bpw_bounds(group)
        between = f"Set `target_bpw` between {least:.2f} and {most:.2f}, such as 4.5."
        if o.target_bpw is None:
            said = "`mlx_method: dynamic-quant` mixes bits to reach an average size, and none is named."
            yield refuse("mlx_dynamic_requires_target", said, between)
        elif not least <= o.target_bpw <= most:
            said = f"No mix of bits in groups of {group} has an average of `target_bpw: {o.target_bpw:g}`."
            yield refuse("budget_infeasible", said, between)
        elif bits and (bits == _BITS[-1] or affine_effective_bpw(bits, group) > o.target_bpw):
            said = (
                f"`q_bits: {bits}` leaves no room to mix bits for `target_bpw: {o.target_bpw:g}`."
            )
            yield refuse("mlx_bits_over_target", said, "Remove `q_bits`.")
    if method == "gptq" and bits not in (None, *_GPTQ_BITS):
        yield refuse(
            "mlx_gptq_bits",
            f"mlx-lm's GPTQ writes {', '.join(map(str, _GPTQ_BITS))} bits, not {bits}.",
            "Set `q_bits: 4`.",
        )
    if method == "dwq" and bits == 8:
        yield refuse(
            "mlx_dwq_requires_lt8",
            f"{named} learns to correct a loss that `q_bits: 8` hardly has.",
            "Set `q_bits: 4`, or `mlx_method: convert` for 8 bits.",
        )
    if method == "awq" and model.config_loaded and model.model_type not in MLX_AWQ_MODEL_TYPES:
        yield refuse(
            "mlx_awq_unsupported_model",
            f"mlx-lm's AWQ knows {', '.join(sorted(MLX_AWQ_MODEL_TYPES))}, not {model.model_type}.",
            "Set `mlx_method: gptq`, `dwq` or `convert`.",
        )
    kind = model.model_type
    if kind and mlx_lm_reads("qwen3_5" if kind == "qwen3_5_text" else kind) is False:
        yield refuse(
            "mlx_model_type_unsupported",
            f"The mlx-lm on this computer has no {kind} models.",
            "Export with `format: gguf`, or install a newer mlx-lm.",
        )
    if model.non_interval_hybrid:
        yield refuse(
            "mlx_uneven_hybrid",
            "MLX runs a hybrid whose full-attention layers are evenly spaced, and in this model they are not.",
            "Convert it with `full_attn_ratio`, or export with `format: gguf`.",
        )


def _low_and_high_bits(target: float, low: int | None, group_size: int | None) -> tuple[int, int]:
    cost = {b: affine_effective_bpw(b, group_size or _GROUP) for b in _BITS}
    if low is None:
        low = max((b for b in _BITS[:-1] if cost[b] <= target + 1e-9), default=_BITS[0])
    higher = [b for b in _BITS if b > low]
    return low, next((b for b in higher if cost[b] >= target - 1e-9), higher[-1])


def _read_safetensors_headers(directory: Path) -> tuple[int, dict[str, Any]]:
    tensors: dict[str, Any] = {}
    for file in sorted(directory.glob("*.safetensors")):
        tensors |= read_safetensors_header(file).tensors
    return sum(t.end - t.begin for t in tensors.values()), tensors


def _measured_bpw(out: Path, original: Path) -> dict[str, Any]:
    size = _read_safetensors_headers(out)[0]
    params = sum(math.prod(t.shape) for t in _read_safetensors_headers(original)[1].values())
    if not size or not params:
        return {}
    bpw = round(8.0 * size / params, 4)
    return {"measured_bpw": bpw, "weight_bytes": size, "param_count": params}


def regular_hybrid(config: dict[str, Any]) -> bool:
    text = config.get("text_config") or config
    every = text.get("full_attention_interval", 4)
    kinds = text.get("layer_types")
    if type(every) is not int or every < 1:
        return False
    if kinds is None:
        return True
    regular = [
        "linear_attention" if (i + 1) % every else "full_attention" for i in range(len(kinds))
    ]
    return kinds == regular and len(kinds) == text.get("num_hidden_layers", len(kinds)) > 0


def is_mlx_stageable_qwen35_text(config: dict[str, Any]) -> bool:
    return config.get("model_type") == "qwen3_5_text" and regular_hybrid(config)


@contextlib.contextmanager
def stage_mlx_compatible_source(source: Path) -> Iterator[Path]:
    config = _read_json_dict(source / "config.json") or {}
    if not is_mlx_stageable_qwen35_text(config):
        yield source
        return
    with tempfile.TemporaryDirectory(prefix="actuator-mlx-qwen35-") as folder:
        staged = Path(folder)
        for file in source.resolve().iterdir():
            if file.name != "config.json":
                (staged / file.name).symlink_to(file)
        text = json.dumps({**config, "model_type": "qwen3_5"}, indent=2, ensure_ascii=False)
        (staged / "config.json").write_text(text + "\n", encoding="utf-8")
        yield staged


def with_defaults(o: MlxOptions) -> MlxOptions:
    group, bits = MLX_FIXED_MODES.get(o.q_mode, (o.q_group_size, o.q_bits))
    if o.q_mode == "affine" and o.mlx_method not in ("convert", "dynamic-quant"):
        bits = bits or 4
        group = group or _GROUP
    return replace(o, q_bits=bits, q_group_size=group or (_GROUP if o.quant_predicate else None))


def _mlx_lm(program: str, flags: Mapping[str, Any], *, cwd: Path | None = None) -> None:
    cmd = [sys.executable, "-m", "actuator.actuators._mlx_compress", program]
    for flag, value in flags.items():
        if value is not None:
            cmd += [flag] if value is True else [flag, str(value)]
    done = subprocess.run(cmd, cwd=cwd)
    if done.returncode != 0:
        raise ActuatorRefusal(f"mlx_lm {program} exited {done.returncode}. Nothing was exported.")


def _convert(source: Path, out: Path, o: MlxOptions) -> None:
    flags: dict[str, Any] = {"--hf-path": source, "--mlx-path": out}
    if o.quantizes:
        flags |= {"-q": True, "--q-mode": o.q_mode, "--q-bits": o.q_bits}
        flags |= {"--q-group-size": o.q_group_size, "--quant-predicate": o.quant_predicate}
    _mlx_lm("convert", flags)


def run_mlx_compress(
    model_dir: str | Path,
    out: str | Path,
    o: MlxOptions,
    *,
    calibration_texts: Sequence[str] | None = None,
    dwq_cache_targets: bool = True,
) -> dict[str, Any]:
    """Write ``model_dir`` to ``out`` as ``o`` asks; returns what to record about the result."""
    model = Path(model_dir).expanduser().resolve()
    to = {"--mlx-path": Path(out).expanduser().resolve()}
    with (
        stage_mlx_compatible_source(model) as source,
        tempfile.TemporaryDirectory(prefix="actuator-mlx-") as name,
    ):
        work = Path(name)
        given: dict[str, Any] = {"--model": source, "--seed": _SEED}
        if o.mlx_method == "convert":
            _convert(source, to["--mlx-path"], o)
        elif o.mlx_method == "dynamic-quant":
            low, high = _low_and_high_bits(o.target_bpw, o.q_bits, o.q_group_size)
            given |= {"--target-bpw": o.target_bpw, "--low-bits": low, "--high-bits": high}
            groups = dict.fromkeys(("--low-group-size", "--high-group-size"), o.q_group_size)
            _mlx_lm("dynamic_quant", {**given, **groups, **to}, cwd=work)
            measured = _measured_bpw(to["--mlx-path"], model)
            return {**measured, "target_bpw": o.target_bpw} if measured else {}
        else:
            given |= {"--bits": o.q_bits, "--group-size": o.q_group_size}
            if o.mlx_method == "dwq" and calibration_texts is not None:
                data = work / "data"
                data.mkdir()
                rows = "".join(
                    json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in calibration_texts
                )
                (data / "train.jsonl").write_text(rows, encoding="utf-8")
                batch = min(4, len(calibration_texts) // 2)
                held = min(32, max(batch, len(calibration_texts) // 5))
                given |= {
                    "--data-path": data,
                    "--num-samples": len(calibration_texts) - held,
                    "--valid-samples": held,
                    "--batch-size": batch,
                }
            if o.mlx_method == "dwq" and (dwq_cache_targets or o.quant_predicate):
                _convert(source, work / "student", o)
                to["--quantized-model"] = work / "student"
            if o.mlx_method == "dwq" and dwq_cache_targets:
                given["--target-dir"] = work / "targets"
                _mlx_lm("dwq", {**given, "--targets-only": True})
            _mlx_lm(o.mlx_method, {**given, **to})
    return {}


def _main() -> None:
    import mlx.core as mx
    from mlx_lm import cli
    from mlx_lm.quant import dwq

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--valid-samples", type=int, default=32)
    own, sys.argv[1:] = parser.parse_known_args()
    dwq.load_data = functools.partial(dwq.load_data, num_valid_samples=own.valid_samples)
    mx.set_cache_limit(1 << 30)
    cli.main()


if __name__ == "__main__":
    _main()

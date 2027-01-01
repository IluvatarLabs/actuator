"""Export entry points: GGUF, TorchAO, vLLM/llm-compressor, SpinQuant rotation, REAP and MLX.

The GGUF driver and the model-source helpers live in ``_quantize_gguf`` and ``_quantize_source``;
every one of their names is reachable here too, as ``quantize.<name>``."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any

from actuator.actuators import _quantize_gguf as _qg, _quantize_source as _qs
from actuator.actuators._calibration import (
    Calibration,
    held_out_of,
    prepare_calibration_texts,
    run_training_rows,
)
from actuator.actuators.export import ExportArtifact, export_backend_native, export_checkpoint
from actuator.errors import ActuatorRefusal, install_command, installer_command
from actuator.recipes.contracts import PACKED, VLLM_SCHEMES, CompatFinding, refuse
from actuator.recipes.registry import VLLM_KV_DTYPES
from actuator.recipes.schema.fields import Count, Share, checked, option, setting
from actuator.recipes.schema.options import Options, Word, coded, one_of

TORCHAO_SCHEMES: dict[str, str] = {
    "int4": "4-bit weights in groups of 128 (Int4WeightOnlyConfig; an Ampere or newer NVIDIA GPU)",
    "int8": "8-bit weights, one scale per row (IntxWeightOnlyConfig)",
    "fp8-fp8": (
        "8-bit float weights and activations, one scale per row "
        "(Float8DynamicActivationFloat8WeightConfig; an Ada or newer NVIDIA GPU)"
    ),
    "nvfp4": (
        "4-bit float weights and activations in blocks of 16 "
        "(NVFP4DynamicActivationNVFP4WeightConfig; a Blackwell NVIDIA GPU)"
    ),
    "mxfp8": (
        "8-bit float weights and activations in blocks of 32 "
        "(MXDynamicActivationMXWeightConfig; a Blackwell NVIDIA GPU)"
    ),
    "cactus": "8-bit weights in groups of 32, Cactus's layout (IntxWeightOnlyConfig)",
}
TORCHAO_UNSUPPORTED: dict[str, str] = {
    "fp8-int4": "needs mslk kernels and torchao 0.18 cannot save 4-bit weights",
    "int8-int4": "mobile ExecuTorch scheme unties output",
    "phone-deployment": "alias for int8-int4",
    "mxfp4": "use --vllm MXFP4 or --gguf mxfp4_moe",
    "ste-1.58": "use --gguf tq1_0 / tq2_0",
    "ste-2bit": "use --gguf q2_k / tq2_0",
}


def __getattr__(name: str) -> Any:
    for found in (_qg, _qs):
        if hasattr(found, name):
            return getattr(found, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_VllmKv = coded(one_of(*VLLM_KV_DTYPES) | None, "kv_quant_unsupported_runtime")


class Packs(Options):
    """What every format takes."""

    format: one_of(*PACKED) = setting("gguf", "What to write.")
    export_anyway: bool = setting(False, "Go on with a model that its check held back.")


class GgufFiles(Packs):
    quant: Annotated[Any, checked(lambda quant: gguf_types(quant))] = setting(
        None, "Types to write, such as `q4_k_m`.", was=("quantization",)
    )
    imatrix: bool | None = setting(None, "Measure on your rows which weights matter.")
    ollama: Any = setting(None, "Name to give it in Ollama.")
    ollama_replace: bool = setting(False, "Replace a model of that name.")
    multimodal_export: bool = setting(False, "Its pictures are not needed, so say nothing.")


class TorchaoFiles(Packs):
    scheme: Word = setting("int4", "Format, such as `int4`.", was=("quant", "quantization"))


class MlxFiles(Packs):
    dwq_cache_targets: bool = setting(False, "Keep the original's answers on disk.")
    calibration_mode: Calibration = setting("full", "Which words of the rows count.")
    calibration_mix: Share = setting(0.3, "Share of your rows beside general text.")


@dataclass(frozen=True)
class VllmOptions:
    scheme: Annotated[
        one_of(*VLLM_SCHEMES, case=str.upper), option("Format.", was=("quant", "quantization"))
    ] = "FP8_DYNAMIC"
    algorithm: Annotated[
        one_of("none", "rtn", "gptq", "autoround"),
        option("How values are rounded.", was=("method",)),
    ] = "rtn"
    pre_transform: Annotated[
        one_of("none", "spinquant", "smoothquant", "awq", "quip"),
        option("What is done to the weights before."),
    ] = "none"
    kv_quant: Annotated[_VllmKv, option("Type of the cache.")] = None
    block_size: Annotated[Count | None, option("Size of the blocks of a rotation.")] = None
    calibration_mode: Annotated[Calibration, option("Which words of the rows count.")] = "full"
    calibration_mix: Annotated[Share, option("Share of your rows beside general text.")] = 0.3
    fp4: Annotated[bool, option("Allow 4-bit floating point.")] = False
    calibration_data: str | Path | None = None
    chat: bool | None = None
    leave_out: Collection[str] = ()
    ignore_extra: Sequence[str] | None = None


_PAIRS = {
    "none": ("rtn", "gptq", "autoround"),
    "awq": ("rtn", "gptq"),
    "quip": ("gptq",),
    "smoothquant": ("rtn",),
    "spinquant": ("rtn",),
}


def vllm_problems(step: Any) -> Iterator[CompatFinding]:
    """What llm-compressor or vLLM does not have: the pairs of methods its own tests cover."""
    o = step.options
    if o.algorithm not in _PAIRS[o.pre_transform]:
        bare = (o.pre_transform, o.algorithm) == ("awq", "none")
        yield refuse(
            "vllm_awq_requires_quantizer" if bare else "vllm_unverified_modifier_pair",
            "`pre_transform: awq` only prepares weights, and `algorithm: none` never quantizes them."
            if bare
            else f"llm-compressor does not support `pre_transform: {o.pre_transform}` with `algorithm: {o.algorithm}`.",
            f"Set `algorithm: {' or '.join(_PAIRS[o.pre_transform])}`.",
        )
    if o.pre_transform == "smoothquant" and not o.scheme.startswith(("W8A8", "FP8")):
        yield refuse(
            "vllm_smoothquant_scheme_mismatch",
            f"SmoothQuant prepares weights and activations for 8 bits, not for `scheme: {o.scheme}`.",
            "Set `scheme: W8A8` or `FP8_DYNAMIC`.",
        )
    if o.fp4 and o.scheme not in ("NVFP4", "MXFP4"):
        yield refuse(
            "vllm_w4a4_fp4_conflation",
            f"`fp4: true` asks for 4-bit floats, and `scheme: {o.scheme}` is another format.",
            "Set `scheme: NVFP4`, or remove `fp4`.",
        )
    if o.kv_quant == "fp8" and (step.model.is_mla or step.model.is_fused_qkv):
        yield refuse(
            "vllm_kv_fp8_requires_separate_kv",
            f"`kv_quant: fp8` needs layers for keys and values apart, and {step.model.model_type} "
            "models keep them together.",
            "Remove `kv_quant`.",
        )


def torchao_problems(step: Any) -> Iterator[CompatFinding]:
    scheme = step.options.scheme or "int4"
    if scheme not in TORCHAO_SCHEMES:
        why = TORCHAO_UNSUPPORTED.get(scheme, "TorchAO has no such scheme")
        yield refuse(
            "torchao_scheme_unsupported",
            f"`scheme: {scheme}` cannot be written: {why}.",
            f"Set `scheme` to {', '.join(TORCHAO_SCHEMES)}.",
        )


def rotate_problems(step: Any) -> Iterator[CompatFinding]:
    """Whether a model is made of blocks of the size to rotate."""
    if step.model.absorbable_rotation is False:
        yield refuse(
            "rotation_non_absorbable_arch",
            "Offline weight rotation cannot be absorbed into this architecture's normalization.",
            "Skip `rotate`, and calibrate with `imatrix: true` or `target_vram` instead.",
        )
    o = step.options
    block = o.block_size
    even = block == "auto" or (block & (block - 1) == 0)
    heads = step.model.head_dim or 0
    if (
        o.transform_type == "random-hadamard"
        and even
        and ("r2" not in o.rotations or (heads & (heads - 1) == 0))
    ):
        yield refuse(
            "rotate_random_hadamard_unused",
            "Blocks of a power of 2 are always turned by the fixed rotation, so `transform_type: "
            "random-hadamard` would do nothing.",
            "Remove `transform_type`, or name a `block_size` that is no power of 2.",
        )
    shared = math.gcd(step.model.hidden_size or 0, heads)
    if o.transform_type == "hadamard" and not (even and (block == "auto" or shared % block == 0)):
        fits = f" that divides {shared}" if shared else ""
        yield refuse(
            "rotate_block_size_indivisible",
            f"The fixed rotation turns blocks of a power of 2{fits}, not of {block}.",
            "Remove `block_size`: Actuator then takes the largest that fits.",
        )


def torchao_ready() -> None:
    if importlib.util.find_spec("torchao") is None:
        raise ActuatorRefusal("--torchao needs torchao (NVIDIA Linux). Use --mlx or --gguf.")


def vllm_ready() -> Path:
    from actuator.adapters.llmcompressor import python as environment

    py = environment()
    if not py.is_file():
        cmd = installer_command("--with-llmcompressor")
        raise ActuatorRefusal(
            f"--vllm needs llm-compressor ({py}). Run {cmd}.",
            code="export_tools_missing",
            facts={"tool": "llm-compressor", "path": str(py)},
            remedies=({"addon": "vllm-export"}, {"command": cmd}),
        )
    return py


def mlx_ready() -> None:
    if importlib.util.find_spec("mlx_lm") is None:
        raise ActuatorRefusal(f"--mlx needs mlx-lm ({install_command('mlx')}).")


def _torchao_config(scheme: str) -> Any:
    import torch
    from torchao.prototype import mx_formats as mx
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Int4WeightOnlyConfig,
        IntxWeightOnlyConfig,
        PerAxis,
        PerGroup,
        PerRow,
    )

    if scheme == "int4":
        return Int4WeightOnlyConfig(group_size=128, int4_packing_format="tile_packed_to_4d")
    if scheme in ("int8", "cactus"):
        return IntxWeightOnlyConfig(
            weight_dtype=torch.int8, granularity=PerAxis(0) if scheme == "int8" else PerGroup(32)
        )
    if scheme == "fp8-fp8":
        return Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
    if scheme == "nvfp4":
        return mx.NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel=False)
    return mx.MXDynamicActivationMXWeightConfig(
        activation_dtype=torch.float8_e4m3fn, weight_dtype=torch.float8_e4m3fn
    )


def torchao(model_dir: str | Path, out: str | Path, scheme: str) -> ExportArtifact:
    torchao_ready()
    from importlib.metadata import version

    def write(source: Path, path: Path) -> None:
        import torch
        from transformers import AutoConfig, TorchAoConfig

        from actuator.adapters.loading import loaders

        model_cls, tok_cls = loaders(None, AutoConfig.from_pretrained(source))
        model = model_cls.from_pretrained(
            source,
            dtype=torch.bfloat16,
            device_map="auto",
            quantization_config=TorchAoConfig(_torchao_config(scheme), modules_to_not_convert=None),
            use_kernels=False,
        )
        model.save_pretrained(path)
        tok_cls.from_pretrained(source).save_pretrained(path)

    return export_checkpoint(
        Path(model_dir),
        out,
        converter=write,
        format_name=f"torchao-{scheme}",
        exporter=f"transformers TorchAoConfig, torchao {version('torchao')}",
        quantized=True,
    )


def _calibration_texts(
    model_dir: Path,
    backend: str,
    *,
    calibration_data: str | Path | None = None,
    calibration_mode: str = "full",
    calibration_mix: float = 0.3,
    chat: bool | None = None,
    limit: int = _qs.CALIBRATION_ROWS,
    leave_out: Collection[str] = (),
) -> list[str] | None:
    if calibration_mode == "assistant-masked":
        raise ActuatorRefusal(f"--calibration-mode assistant-masked is GGUF-only, not {backend}.")
    if calibration_data is None:
        return None
    return prepare_calibration_texts(
        calibration_data,
        model_dir=model_dir,
        mode=calibration_mode,
        mix=float(calibration_mix),
        limit=limit,
        chat=chat,
        leave_out=leave_out,
    )


def _run_llmcomp(
    model_dir: str | Path,
    out: str | Path,
    args: tuple[Any, ...],
    options: dict[str, Any],
    fmt: str,
    label: str,
    *,
    quantized: bool,
    cal: Sequence[str] | None = None,
) -> ExportArtifact:
    """Run llm-compressor in its own environment on ``model_dir``."""
    from actuator.adapters.llmcompressor import runner

    py = vllm_ready()

    def write(src: Path, path: Path) -> None:
        with tempfile.TemporaryDirectory(prefix="actuator-llmcomp-") as work:
            given = {**options, "out": path}
            if cal is not None:
                rows = Path(work) / "calibration.jsonl"
                rows.write_text(
                    "".join(json.dumps({"text": t}) + "\n" for t in cal), encoding="utf-8"
                )
                given["calibration"] = rows
            done = subprocess.run(runner.command(py, src, *args, **given), check=False)
        if done.returncode != 0:
            why = "refused" if done.returncode == runner.REFUSED else f"exited {done.returncode}"
            raise ActuatorRefusal(f"llm-compressor {why}.")

    return export_checkpoint(
        Path(model_dir),
        out,
        converter=write,
        format_name=fmt,
        exporter=f"{label} ({py})",
        quantized=quantized,
    )


def vllm(model_dir: str | Path, out: str | Path, **given: Any) -> ExportArtifact:
    """Write for vLLM; ``given`` are ``VllmOptions``' fields."""
    o = VllmOptions(**given)
    cal = _calibration_texts(
        Path(model_dir),
        "--vllm",
        calibration_data=o.calibration_data,
        calibration_mode=o.calibration_mode,
        calibration_mix=o.calibration_mix,
        chat=o.chat,
        leave_out=o.leave_out,
    )
    opts = {
        "action": "quantize",
        "pre_transform": o.pre_transform,
        "algorithm": o.algorithm,
        "kv_quant": "fp8" if o.kv_quant == "fp8" else "none",
        "block_size": o.block_size,
        "ignore_extra": o.ignore_extra,
    }
    return _run_llmcomp(
        model_dir,
        out,
        (o.scheme,),
        opts,
        f"compressed-tensors-{o.scheme.lower()}",
        "llm-compressor",
        quantized=True,
        cal=cal,
    )


def rotate(
    model_dir: str | Path,
    out: str | Path,
    *,
    rotations: Sequence[str] | str = ("r1", "r2"),
    block_size: int | None = None,
    transform_type: str | None = None,
) -> ExportArtifact:
    items = rotations.split(",") if isinstance(rotations, str) else list(rotations)
    return _run_llmcomp(
        model_dir,
        out,
        (),
        {"action": "rotate", "rotations": items, "block_size": block_size},
        "rotated-16bit",
        "llm-compressor spinquant",
        quantized=False,
    )


def prune(
    model_dir: str | Path,
    out: str | Path,
    *,
    method: str = "reap",
    keep_ratio: float = 0.75,
    calibration_samples: int | None = None,
    ignore_extra: Sequence[str] | None = None,
    **calibration: Any,
) -> ExportArtifact:
    cal = _calibration_texts(
        Path(model_dir),
        "compress prune",
        limit=calibration_samples or _qs.CALIBRATION_ROWS,
        **calibration,
    )
    if not cal:
        raise ActuatorRefusal("REAP MoE pruning requires --calibration-data FILE.")
    return _run_llmcomp(
        model_dir,
        out,
        (),
        {"action": "prune", "keep_ratio": keep_ratio, "ignore_extra": ignore_extra},
        f"pruned-{method}",
        "llm-compressor reap",
        quantized=False,
        cal=cal,
    )


def mlx(
    model_dir: str | Path,
    out: str | Path,
    *,
    dwq_cache_targets: bool = True,
    export_anyway: bool = False,
    **options: Any,
) -> ExportArtifact:
    """Export for Apple Silicon; ``options`` are mlx-lm's and the calibration's."""
    from actuator.actuators import _mlx_compress

    src = _qs._unwrap_local_model_dir(model_dir, export_anyway=export_anyway)
    mlx_ready()
    ours = ("calibration_data", "calibration_mode", "calibration_mix", "chat", "leave_out")
    texts = _calibration_texts(src, "--mlx", **{k: options.pop(k) for k in ours if k in options})
    texts = None if texts is None else [t for t in texts if t.strip()]
    chosen = _mlx_compress.with_defaults(_mlx_compress.MlxOptions(**options))
    if chosen.mlx_method == "dwq" and (len(texts) < 2 if texts is not None else _qs._env_offline()):
        raise ActuatorRefusal(
            "`mlx_method: dwq` learns from two texts or more, and it downloads some where none are "
            "given. Give them with `calibration_data`. Nothing was exported.",
            code="calibration_data_missing",
        )
    found: dict[str, Any] = {}

    def convert(source: Path, path: Path) -> None:
        found.update(
            _mlx_compress.run_mlx_compress(
                source, path, chosen, calibration_texts=texts, dwq_cache_targets=dwq_cache_targets
            )
        )

    made = export_checkpoint(
        src, out, converter=convert, format_name="mlx", quantized=chosen.quantizes
    )
    settled = {k: getattr(chosen, k) for k in ("mlx_method", "q_bits", "q_mode")}
    return replace(made, metadata={**made.metadata, **settled, **found})


_BUDGETS = ("target_vram", "max_kld", "allocation")
_WEIGHED = (*_BUDGETS, "prune_experts", "trim_vocab")
_SETTLED = (
    "scheme",
    "pre_transform",
    "algorithm",
    "mlx_method",
    "q_bits",
    "q_mode",
    "measured_bpw",
)


@dataclass(frozen=True)
class ExportContext:
    """What an export knows besides its options: model/adapter, run, and default calibration rows."""

    model: Path
    run: Path | None = None
    recipe: Any = None
    rows: str | Path | None = None
    judged_later: bool = False
    export_anyway: bool = False
    log: Path | None = None
    making: str | None = None
    verbose: bool = False

    @contextlib.contextmanager
    def whole(self, out: Path) -> Iterator[Path]:
        if not _qs.is_adapter(self.model):
            yield self.model
            return
        beside = Path(os.path.abspath(out))
        staging = beside.with_name(f".{beside.name}.merged")
        shutil.rmtree(staging, ignore_errors=True)
        try:
            yield _qs.merged(self.run, self.model, staging, recipe=self.recipe)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def calibration(self, named: str | Path | None) -> dict[str, Any]:
        rows = named or self.rows or run_training_rows(self.run)
        return {
            "calibration_data": rows,
            "chat": _qs.trained_as_chat(self.run, rows, recipe=self.recipe),
            "leave_out": held_out_of(rows, self.run),
        }


@dataclass(frozen=True)
class Exported:
    """What ``run`` wrote: each file's type, artifact and Modelfile, and what it settled on."""

    path: Path
    files: list[tuple[str, ExportArtifact, Path | None]]
    settings: dict[str, Any]
    calibration_data: str | None = None
    ollama: Sequence[str] = ()


def gguf_types(quant: str | Sequence[str] | None) -> list[str]:
    asked = _qg.GGUF_DEFAULT if quant is None else quant
    names = asked.split(",") if isinstance(asked, str) else asked
    types = list(dict.fromkeys(str(raw).strip().lower() for raw in names if str(raw).strip()))
    unknown = [n for n in types if n not in _qg.GGUF_TYPES]
    if unknown or not types:
        raise ActuatorRefusal(
            f"--quant {quant}: {', '.join(unknown) or 'no type'} is not one of llama-quantize's "
            f"types, which are {', '.join(_qg.GGUF_TYPES)}. Nothing was exported."
        )
    return types


def _gguf_rows(given: dict[str, Any], ctx: ExportContext) -> dict[str, Any]:
    named = given.pop("calibration_data", None)
    weigh = given.pop("imatrix", None)
    if given.get("imatrix_path"):
        weigh = None if "trim_vocab" in given else False
    goes_by_rows = (
        named
        or given.get("calibration_mode", "full") != "full"
        or any(n in given for n in _WEIGHED)
    )
    if weigh is False or not (weigh or goes_by_rows):
        return {"calibration_mode": "full"}
    found = ctx.calibration(named)
    if weigh and found["calibration_data"] is None:
        raise ActuatorRefusal(
            "--imatrix builds the importance matrix from a run's training rows or "
            f"--calibration-data, and {ctx.model} has no local training rows. Pass "
            "--calibration-data FILE, or leave out --imatrix. Nothing was exported.",
            code="calibration_data_missing",
        )
    return found


def _export_gguf(given: dict[str, Any], out: Path, ctx: ExportContext) -> Exported:
    types = gguf_types(given.pop("quant", None))
    ollama = given.pop("ollama", None)
    replaces = bool(given.pop("ollama_replace", False))
    auto_mmproj = bool(given.pop("multimodal_export", False))
    names: list[str] = []
    if ollama:
        _qs.refuse_without_ollama()
        names = _qs.ollama_names(ollama, types[:1] if any(n in given for n in _BUDGETS) else types)
        _qs.refuse_taken_ollama(names, replace=replaces)
    given |= _gguf_rows(given, ctx)
    given["skip_final_judge"] = ctx.judged_later
    if given.get("no_judge") or (ctx.judged_later and "max_kld" not in given):
        given |= {"no_judge": True, "eval_data": None}
    if ctx.recipe is not None:
        given["system"] = ctx.recipe.transform.system_prompt
    elif ctx.run is not None:
        given["system"] = _qs.system_prompt(ctx.run)
    given |= {"judge_run": ctx.run, "log": ctx.log, "making": ctx.making, "verbose": ctx.verbose}
    if _qs.is_adapter(ctx.model):
        _qg.gguf_ready(types, **given)
    with ctx.whole(out) as whole:
        run_opts = dict(given)
        if (
            auto_mmproj
            and not run_opts.get("mmproj")
            and not (run_opts.get("text_only") or run_opts.get("trim_vocab"))
            and _qg.folder_supports_mmproj(whole, run_opts.get("converter"))
        ):
            run_opts["mmproj"] = True
        written = _qg.gguf(whole, out, types, **run_opts)
    text_written = [(k, a, mf) for k, a, mf in written if k != "mmproj"]
    if names:
        _qs.add_to_ollama(
            out, {n: m[2] for n, m in zip(names, text_written, strict=True)}, replace=replaces
        )
    path = Path(text_written[0][1].path) if len(text_written) == 1 else out
    return Exported(path, written, {}, given.get("calibration_data"), names)


def run(options: Mapping[str, Any], out_dir: str | Path, *, ctx: ExportContext) -> Exported:
    """Write ``ctx.model`` to ``out_dir`` in ``options["format"]``."""
    given = {k: v for k, v in options.items() if v is not None}
    form = given.pop("format")
    if form in PACKED:
        from actuator.recipes.compat import check, inspect_model_traits
        from actuator.recipes.hardware import detect

        model = inspect_model_traits(ctx.model)
        if model.artifact_kind == "adapter":
            model = replace(model, artifact_kind="merged")
        if form == "gguf":
            given = _qg.with_auto_mmproj(model, given)
        rows = given.get("calibration_data") or ctx.rows or run_training_rows(ctx.run)
        opts = {**given, "calibration_data": rows} if form in ("gguf", "vllm") else given
        check(
            f"quantize_{form}",
            model=model,
            options=opts,
            machine=detect(),
            export_anyway=ctx.export_anyway,
        ).raise_if_incompatible()
    out = Path(out_dir)
    if form == "gguf":
        return _export_gguf(given, out, ctx)
    if form == "merged":
        writer: Callable[..., ExportArtifact] = export_backend_native
        given["exporter"] = shutil.move if _qs.is_adapter(ctx.model) else shutil.copytree
    elif form == "torchao":
        scheme = given.get("scheme") or (_qs.qat_scheme(ctx.run) if ctx.run is not None else None)
        if not scheme:
            raise ActuatorRefusal(
                f"--torchao needs a scheme: {', '.join(TORCHAO_SCHEMES)}. Only the export of a run "
                f"trained for one (training.qat_scheme) has its own, and {ctx.model} is not. Nothing was exported."
            )
        given["scheme"] = scheme
        torchao_ready()
        writer = torchao
    elif form == "vllm":
        vllm_ready()
        given |= ctx.calibration(given.get("calibration_data"))
        writer = vllm
    else:
        mlx_ready()
        if given.get("mlx_method") == "dwq":
            given |= ctx.calibration(given.get("calibration_data"))
        given["export_anyway"] = ctx.export_anyway
        writer = mlx
    with ctx.whole(out) as whole:
        if out.exists():
            out.rmdir()
        made = writer(whole, out, **given)
    settled = {k: v for k, v in {**given, **made.metadata}.items() if k in _SETTLED}
    return Exported(
        Path(made.path), [(made.format, made, None)], settled, given.get("calibration_data")
    )

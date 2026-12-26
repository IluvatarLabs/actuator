"""What the GPU, the rows and the steps before it must be for the format a step writes."""

from __future__ import annotations

import re
from collections.abc import Iterator

from actuator.recipes.compat.files import on_disk, run_dataset
from actuator.recipes.compat.step import Step
from actuator.recipes.contracts import PACKED, CompatFinding, fix, refuse, warn

# The first generation of NVIDIA GPUs that computes in a number format, and its compute capability.
_FORMATS = (
    (re.compile("nvfp4|mxfp"), (10, 0), "a Blackwell"),
    (re.compile("fp8|float8|e4m3"), (8, 9), "an Ada (RTX 40)"),
    (re.compile("int4"), (8, 0), "an Ampere (RTX 30)"),
)
# What each low-bit training can be written as.
_GRIDS = {
    "1.58": ("tq1", "tq2", "1.58", "2bit"),
    "2": ("tq2", "iq2", "q2_", "2bit", "2-bit", "int2"),
}


def _needs(step: Step) -> Iterator[tuple[str, str, tuple[int, int], str]]:
    """The settings that need a GPU of some generation: each with its value, and that generation."""
    o = step.options
    packs = step.kind == "quantize_vllm"
    named = {"scheme": packs and o.scheme, "kv_quant": packs and o.kv_quant}
    torchao = not step.builds_no_torchao  # where it is not built, that is said already
    if step.kind == "quantize_torchao":
        named = {"scheme": torchao and (o.scheme or "int4")}
    elif step.trains:
        named = {
            "training.qat_scheme": torchao and step.engine != "mlx" and step.s.qat_scheme,
            "training.fp8_training": step.s.fp8_training and "fp8",
        }
        if step.optimizer and step.asked.machine.kind == "cuda":
            least = step.optimizer.min_compute_capability
            yield "training.optim", step.s.optim, least, "an Ampere (RTX 30)"
    elif step.block.trains or step.kind == "recovery_qat":
        scheme = step.asked.context.get("qat_scheme") if step.asked else None
        if scheme:
            named = {"qat_scheme": scheme}
    for key, value in named.items():
        value = str(value or "").lower()
        yield from ((key, value, *of) for asks, *of in _FORMATS if asks.search(value))


def generation(step: Step) -> Iterator[CompatFinding]:
    """A GPU computes in a format from the generation on that has the circuits for it."""
    machine = step.asked.machine
    if machine is None:
        return
    packs = step.kind == "quantize_vllm"
    oldest = min(machine.compute_caps, default=None)
    other = fix("Use another format", scheme="W4A16") if packs else None
    for key, value, least, card in _needs(step):
        falls_back = packs and value == "nvfp4"
        lowest = (7, 5) if falls_back else least
        if machine.kind != "cuda" or (oldest and oldest < lowest):
            has = f"this one is older ({oldest[0]}.{oldest[1]})" if oldest else "there is none here"
            card = "a Turing (RTX 20)" if falls_back else card
            instead = f"remove `{key}`" if step.trains else "make a GGUF file"
            yield refuse(
                "sm_unsupported",
                f"`{key}: {value}` needs {card} or newer NVIDIA GPU, and {has}.",
                f"Run it on such a GPU, or {instead}.",
                *filter(None, [other]),
            )
        elif machine.has_unknown_compute_cap:
            yield warn(
                "sm_unknown",
                f"`{key}: {value}` needs {card} or newer NVIDIA GPU, and this one does not say what"
                " it is.",
                "Check the name of the GPU before a long run.",
            )
        elif oldest < least:
            yield warn(
                "vllm_nvfp4_below_sm100",
                f"`{key}: {value}` is at its best on {card} GPU. On this older one only the "
                "weights are small, and answers come more slowly.",
                "Set `scheme: W4A16`, unless you serve it on a newer GPU.",
                other,
            )


def _learns_from(step: Step) -> str:
    """What of a compression looks at examples, as its setting."""
    o = step.options
    if step.kind == "prune_moe":
        return "prune_moe"
    if step.kind == "quantize_vllm":
        named = {"algorithm": o.algorithm, "pre_transform": o.pre_transform, "kv_quant": o.kv_quant}
        looks = ("gptq", "autoround", "smoothquant", "awq", "fp8")
        return next((f"{key}: {value}" for key, value in named.items() if value in looks), "")
    if step.kind != "quantize_gguf" or o.imatrix_path:
        return ""
    if o.calibration_mode in ("assistant-dense", "assistant-masked"):
        return f"calibration_mode: {o.calibration_mode}"
    return "imatrix: true" if o.imatrix else ""


def rows(step: Step) -> Iterator[CompatFinding]:
    """A compression that looks at examples needs some."""
    looks = _learns_from(step)
    pipe = step.asked.pipe
    given = step.options.calibration_data or (pipe and pipe.calibration_data)
    trained = any(before.trains for before in step.before) or on_disk(run_dataset(step.model_name))
    if looks and not given and not trained and not (step.asked.named and step.asked.draft):
        yield (warn if step.asked.draft else refuse)(
            "calibration_data_missing",
            f"`{looks}` looks at examples to see which weights matter, and there are none.",
            f"Name a file with some in `calibration_data`{', or give `--data`' if pipe else ''}.",
            {"choose": "data"},
        )


def exported(step: Step) -> Iterator[CompatFinding]:
    """An ``export`` step quantizes with nothing to set."""
    form = step.options.format
    if step.kind == "export" and form in PACKED and step.start and step.start.kind != form:
        yield warn(
            "export_ptq_format_use_quantize",
            f"{step.named} writes `{form}` with the plainest settings; `export` has none for it.",
            f"Use a `quantize` step with `format: {form}`.",
        )


def trained_grid(step: Step) -> Iterator[CompatFinding]:
    """Weights trained to sit on a few values lose that training in a format with others."""
    trained = next(
        (
            s
            for s in reversed(step.before)
            if (s.trains and s.s.qat_scheme) or s.kind == "recovery_qat"
        ),
        None,
    )
    scheme = str(trained.s.qat_scheme if trained.trains else "ste-2bit").lower() if trained else ""
    grid = next((name for name in _GRIDS if re.search(rf"\b{name}(?:bit)?$", scheme)), None)
    names = [name.lower() for name in step.quants]
    names += [f"{step.options.q_bits}bit"] if step.options.q_bits else []
    packs = step.kind.startswith("quantize_")
    if grid and packs and names and not all(name.startswith(_GRIDS[grid]) for name in names):
        yield warn(
            "sub4bit_qat_export_grid_mismatch",
            f"{trained.named} trained the weights for `{scheme}`, and {step.named} writes "
            f"{', '.join(names)}, so that training is lost.",
            "Set `quant: tq2_0`.",
        )


def live_steering(step: Step) -> Iterator[CompatFinding]:
    """Steering while a model runs changes no weights."""
    steers = next((s for s in step.before if s.kind == "steer"), None)
    if steers and step.kind.startswith("quantize_") and not step.after("steer_bake"):
        yield refuse(
            "unbaked_live_steer_export",
            "`steer` changes how the model answers while it runs, and no file holds that.",
            "Use `steer_bake`, which writes the change into the weights.",
        )

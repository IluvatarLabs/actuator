"""The program ``actuator export --vllm SCHEME`` runs in llm-compressor's own environment.

llm-compressor 0.14.0.1 needs ``compressed-tensors==0.19.0``, which does not resolve beside the
``[vllm]`` extra's compressed-tensors 0.17.0, so the installer makes it an environment of its own
beside the GGUF toolchain (``--with-llmcompressor``) and :mod:`actuator.actuators.quantize` runs
this file, by its path, with that environment's Python: Unsloth's route for the same export
(2026.10.8: a program of its own, launched by file path in a subprocess). Only
:func:`main` imports llm-compressor, and only there.

What it runs is llm-compressor's documented one-shot recipe (``entrypoints/README.md``):
``QuantizationModifier(targets="Linear", scheme=SCHEME, ignore=["lm_head"])`` and ``oneshot``,
which writes the compressed-tensors checkpoint vLLM serves, with the tokenizer, into
``output_dir`` (``entrypoints/utils.py:99-127``). A scheme whose activation scales are static
needs calibration rows (llm-compressor decides which: ``requires_calibration_data``,
``modifiers/quantization/quantization/mixin.py:298-323``); they are the run's own training rows,
rendered by the caller, tokenized here without a second set of special tokens (a doubled
beginning-of-text token would skew the activation scales) and cut at 2048 tokens, as Unsloth's
runner for the same export does, then handed to llm-compressor's own loader for a
local JSON dataset (``oneshot(dataset="json", dataset_path=DIR, splits="train")``,
``transformers/data/base.py`` ``load_dataset``, ``data_helpers.py:40-108``), which keeps rows that
already hold ``input_ids`` as they are. Every other scheme runs without data.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

__all__ = ["REFUSED", "command", "main"]

REFUSED = 2
"""The exit code for a request the user can fix, its reason on stderr: the CLI's refusal code."""

MAX_LENGTH = 2048
"""Each calibration row's length bound in tokens (Unsloth's ``--max-seq-length`` default)."""


def command(
    python: Path, model: Path, scheme: str, out: Path, calibration: Path | None = None
) -> list[str]:
    """The command line that runs this file with ``python`` (the llm-compressor environment's)."""
    line = [str(python), str(Path(__file__).resolve()), "--model", str(model)]
    line += ["--scheme", scheme, "--out", str(out)]
    return line + (["--calibration", str(calibration)] if calibration is not None else [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="a Hugging Face model directory")
    parser.add_argument("--scheme", required=True, help="a compressed-tensors scheme name")
    parser.add_argument("--out", required=True, help="the directory to write")
    parser.add_argument(
        "--calibration", default=None, help='JSON lines of {"text": ...}, one row each'
    )
    args = parser.parse_args(argv)

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        recipe = QuantizationModifier(
            targets="Linear", scheme=args.scheme.upper(), ignore=["lm_head"]
        )
    except ValueError as exc:  # pydantic's ValidationError: the scheme is not a preset
        print(
            f"llm-compressor has no scheme named {args.scheme} ({exc}). Its scheme names include "
            f"W4A16, W8A8, FP8_DYNAMIC, FP8_BLOCK and NVFP4. Nothing was exported.",
            file=sys.stderr,
        )
        return REFUSED
    if recipe.requires_calibration_data and args.calibration is None:
        print(
            f"{args.scheme} sets its activation scales from calibration rows, and this model is "
            f"not a run's export-native, so there are no training rows to calibrate on. Export "
            f"a run's export-native, or choose a scheme whose activations are dynamic (W4A16, "
            f"W8A8, FP8_DYNAMIC). Nothing was exported.",
            file=sys.stderr,
        )
        return REFUSED

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if not recipe.requires_calibration_data:
        oneshot(model=model, tokenizer=tokenizer, recipe=recipe, output_dir=args.out)
        return 0
    with open(args.calibration, encoding="utf-8") as stream:
        texts = [json.loads(line)["text"] for line in stream if line.strip()]
    with tempfile.TemporaryDirectory(prefix="actuator-calibration-") as rows:
        with open(Path(rows) / "train.json", "w", encoding="utf-8") as stream:
            for text in texts:
                ids = tokenizer(
                    text, add_special_tokens=False, truncation=True, max_length=MAX_LENGTH
                )
                stream.write(json.dumps(dict(ids)) + "\n")
        oneshot(
            model=model,
            tokenizer=tokenizer,
            recipe=recipe,
            output_dir=args.out,
            dataset="json",
            dataset_path=rows,
            splits="train",
            max_seq_length=MAX_LENGTH,
            num_calibration_samples=len(texts),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Judge the quantized files a run exported against the 16-bit model they were made from, on
the run's unseen rows (evaluate the exact artifact in its runtime).

``actuator export RUN/export-native --gguf --quant ...`` converts the run's model to one 16-bit
GGUF and quantizes it to each type asked for; then it calls :func:`judge_export` with the
quantized files and that 16-bit file as ``base``, and deletes the 16-bit file after the
judgement, so the model is converted once. Called without ``base``,
the reference is made here, the way export makes it: llama.cpp's converter from the installer's
toolchain (``<install>/llama.cpp/convert/convert_hf_to_gguf.py`` under this interpreter,
``--outtype auto``, the weights' own 16-bit type), into a staging folder beside the files,
deleted at the end. Each file is then scored against it with llama.cpp's own tool,
``llama-perplexity`` from the same archive (``<install>/llama.cpp/bin``), in the two steps its
README gives (``tools/perplexity/README.md``, b11669): the 16-bit file's logits saved with
``--kl-divergence-base``, then each quantized file read against them with ``--kl-divergence``.
It reports what that tool prints: the mean KL divergence, the perplexity change and how often
both files rank the same token first. Then ``llama-bench``, from the same archive, measures each
file's speed on this machine at its own defaults (512 prompt tokens, 128 generated, five
repetitions; ``tools/llama-bench/README.md``).

The text is the run's unseen rows (``heldout.unseen`` of the receipt's dataset, at most
``heldout.MAX_ROWS``), each as its prompt and its own answer (``heldout.row_text``): the user's
own task, which the run never trained on. ``llama-perplexity`` scores the second half of each
512-token window, so the rows must hold at least 1,024 tokens.

The result is ``quantized.json`` beside the files, with its digest beside it
(``write_with_digest``), the export's own record: the run's ``receipt.json`` is sealed and never
rewritten. It names each file, the run and the reference by name, never by a folder of this
computer, so the export's folder can be shared as it is. Stdlib: the tools run as programs.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from actuator.actuators.export import inspect_artifact
from actuator.actuators.quantize import refuse_dropped_output
from actuator.audit.evidence import write_with_digest
from actuator.errors import ActuatorRefusal

__all__ = ["CONTEXT", "QUANTIZED_FILE", "SCHEMA", "judge_export"]

SCHEMA = "actuator.quantized/v1"
QUANTIZED_FILE = "quantized.json"
CONTEXT = 512
"""``llama-perplexity``'s own window (``params.n_ctx = 512``, ``perplexity.cpp:1992``)."""

_NAMED = re.compile(r"^model-(.+)\.gguf$")
"""``actuator export``'s name for one of several types (``model-<type>.gguf``); a lone type is
``model.gguf``, whose type llama.cpp reports as it loads the file (:data:`_FILE_TYPE`)."""

_FILE_TYPE = re.compile(r"file type\s+=\s*(.+)")
"""llama.cpp's own line for a loaded file's type (``print_info``, ``llama-model-loader.cpp:1870``)."""

_STATISTICS = {
    "kld_mean": re.compile(r"Mean\s+KLD:\s*(-?[\d.]+)"),
    "delta_ppl": re.compile(r"Mean PPL\(Q\)-PPL\(base\)\s*:\s*(-?[\d.]+)"),
    "top_token_agreement": re.compile(r"Same top p:\s*(-?[\d.]+)"),
}
"""The lines ``llama-perplexity --kl-divergence`` prints (``perplexity.cpp:1920``, ``:1926``,
``:1984``); "Same top p" is a percentage."""


def _tool(name: str, *, tools_dir: Path | None = None) -> Path:
    """One of llama.cpp's programs where the installer or auto-bootstrap put them, as
    ``actuator export`` finds ``llama-quantize``: ``<sys.prefix>/llama.cpp`` or
    ``~/.cache/actuator/llama.cpp``."""
    from actuator.actuators._gguf_tools import locate_tools

    exe = f"{name}.exe" if os.name == "nt" and not name.endswith(".exe") else name
    if tools_dir is not None:
        candidate = tools_dir / "bin" / exe
        if candidate.is_file():
            return candidate
    path = locate_tools(need_perplexity=True) / "bin" / exe
    if not path.is_file():
        raise ActuatorRefusal(
            f"The quantized files were not judged: llama.cpp's {name} is not installed beside "
            f"this Actuator (looked for {path}). Actuator's installer puts llama.cpp's programs "
            f"beside Actuator: from the folder you cloned, run sh scripts/install.sh --source ., "
            f"giving it a new folder with --dir or deleting actuator-env first."
        )
    return path


def _run(command: list[str]) -> tuple[str, str]:
    """A tool's standard output (``llama-perplexity``'s statistics, ``llama-bench``'s JSON) and
    standard error (the rest), refused in plain words when it fails."""
    done = subprocess.run(command, capture_output=True, text=True, errors="replace", check=False)
    if done.returncode != 0:
        raise ActuatorRefusal(
            f"The quantized files were not judged: {Path(command[0]).name} exited "
            f"{done.returncode}. Its output ends: {(done.stdout + done.stderr)[-1500:]}"
        )
    return done.stdout, done.stderr


def _text(run_dir: Path) -> tuple[str, int]:
    """The run's unseen rows as one text, and how many rows it holds."""
    from actuator.audit.receipt import read_receipt
    from actuator.eval import heldout

    dataset = read_receipt(run_dir)["run"].get("dataset")
    found = heldout.unseen(dataset)
    if found is None:
        raise ActuatorRefusal(
            f"The quantized files were not judged: they are judged on the run's unseen rows, "
            f"and this run's dataset ({dataset}) is not a split the data step wrote. Runs "
            f"made with `actuator train` always have one."
        )
    rows = found[1]
    return "\n\n".join(heldout.row_text(row) for row in rows) + "\n", len(rows)


def _identity(path: Path) -> dict[str, Any]:
    """A GGUF file's name-and-byte identity (``inspect_artifact``), its path given as the file's
    name: the digest covers only the name and the bytes, so it is unchanged."""
    return {**inspect_artifact(path, format_name="gguf").as_dict(), "path": path.name}


def _speed(bench: Path, file: Path) -> dict[str, float | None]:
    """``llama-bench``'s mean tokens per second for the prompt and for generation."""
    results = json.loads(_run([str(bench), "-m", str(file), "-o", "json"])[0] or "[]")
    speed: dict[str, float | None] = {
        "prompt_tokens_per_second": None,
        "generated_tokens_per_second": None,
    }
    for result in results:
        key = "generated_tokens_per_second" if result.get("n_gen") else "prompt_tokens_per_second"
        speed[key] = float(result["avg_ts"])
    return speed


def judge_export(
    run_dir: str | Path,
    files: Sequence[str | Path],
    *,
    base: Path | None = None,
    speed: bool = True,
    verbose: bool = True,
    tools_dir: Path | None = None,
) -> dict[str, Any]:
    """Judge each quantized GGUF in ``files`` against the 16-bit conversion of ``run_dir``'s
    ``export-native`` on the run's unseen rows, and write the result beside the files.

    ``files`` are the quantized files of one export, all in its ``--out`` directory; ``run_dir``
    is the run whose ``export-native`` was exported (that directory's parent). ``base`` is the
    16-bit GGUF export already made from it, judged against as it is and left for the caller
    to delete; ``None`` converts ``export-native`` here. ``speed`` (default on) also times each
    file with ``llama-bench``. ``verbose`` (default on) prints a line naming each step's tool as
    it starts; off, the caller has said in its own words what is happening.

    Returns the document written to ``quantized.json`` in the files' directory: ``schema``,
    ``run`` (the run folder's name), ``reference`` (how the 16-bit file was made), ``rows``,
    ``context`` and ``files``, one entry per file with ``file`` (its name, beside the document),
    ``artifact`` (its exact byte identity), ``type`` (from the file's
    name, ``model-<type>.gguf``, else as llama.cpp names it), ``kld_mean``, ``delta_ppl`` (its
    perplexity minus the reference's), ``top_token_agreement`` (a fraction), ``rows``, and with
    ``speed`` its
    ``prompt_tokens_per_second`` and ``generated_tokens_per_second``. Refuses, in plain words,
    when it cannot judge; the exported files are left as they are either way."""
    from actuator.actuators._gguf_tools import locate_tools

    run_dir, quantized = Path(run_dir), [Path(file) for file in files]
    if not quantized:
        raise ActuatorRefusal("The quantized files were not judged: none was given.")
    out = quantized[0].parent
    model = run_dir / "export-native"
    run_name = run_dir.resolve().name
    conv_root = (
        tools_dir
        if tools_dir is not None and (tools_dir / "convert" / "convert_hf_to_gguf.py").is_file()
        else locate_tools(need_converter=True)
    )
    converter = conv_root / "convert" / "convert_hf_to_gguf.py"
    if base is None and not converter.is_file():
        raise ActuatorRefusal(
            f"The quantized files were not judged: llama.cpp's GGUF converter, which makes the "
            f"16-bit model they are judged against, is not installed beside this Actuator "
            f"(looked for {converter})."
        )
    if base is None:
        refuse_dropped_output(model, "The quantized files were not judged.")
    perplexity = _tool("llama-perplexity", tools_dir=tools_dir)
    bench = _tool("llama-bench", tools_dir=tools_dir) if speed else None
    text, rows = _text(run_dir)
    judged = []
    # Beside the files, on their disk: a 16-bit file made here is as large as the model.
    with tempfile.TemporaryDirectory(prefix=".actuator-judge-", dir=out) as work:
        corpus, logits = (Path(work) / name for name in ("unseen.txt", "base.kld"))
        if base is None:
            base = Path(work) / "16-bit.gguf"
            made = f"{converter.name} --outtype auto (deleted after judging)"
            if verbose:
                print(f"  converting {model} to a 16-bit GGUF to judge against", flush=True)
            _run(
                [
                    sys.executable,
                    str(converter),
                    str(model),
                    "--outfile",
                    str(base),
                    "--outtype",
                    "auto",
                ]
            )
        else:
            made = f"{base.name}, the 16-bit GGUF actuator export converted"
        corpus.write_text(text, encoding="utf-8")
        # Bind every observation to the existing export identity (relative name plus bytes). The
        # reference may be deleted after judging and candidate paths may later be renamed or
        # replaced; their recorded identities keep those different bytes from inheriting scores.
        reference = _identity(base)
        # The reference's logits, saved once (large: about 2 bytes per vocabulary entry for
        # every scored token), then each quantized file read against them.
        _run(
            [
                str(perplexity),
                "-m",
                str(base),
                "-f",
                str(corpus),
                "-c",
                str(CONTEXT),
                "--kl-divergence-base",
                str(logits),
            ]
        )
        for path in quantized:
            artifact = _identity(path)
            if verbose:
                print(f"  judging {path.name} (llama-perplexity)", flush=True)
            output = "\n".join(
                _run(
                    [
                        str(perplexity),
                        "-m",
                        str(path),
                        "--kl-divergence-base",
                        str(logits),
                        "--kl-divergence",
                    ]
                )
            )
            found = {key: pattern.search(output) for key, pattern in _STATISTICS.items()}
            if not all(found.values()):
                raise ActuatorRefusal(
                    f"The quantized files were not judged: llama-perplexity printed no KL "
                    f"statistics for {path.name}. It needs at least {2 * CONTEXT} tokens of "
                    f"text, and the run's {rows} unseen rows may hold fewer. Its output ends: "
                    f"{output[-800:]}"
                )
            named, reported = _NAMED.match(path.name), _FILE_TYPE.search(output)
            entry: dict[str, Any] = {
                "file": path.name,
                "artifact": artifact,
                "type": named.group(1)
                if named
                else (reported.group(1).strip() if reported else None),
                "kld_mean": float(found["kld_mean"].group(1)),
                "delta_ppl": float(found["delta_ppl"].group(1)),
                "top_token_agreement": float(found["top_token_agreement"].group(1)) / 100.0,
                "rows": rows,
            }
            if bench is not None:
                entry.update(_speed(bench, path))
            judged.append(entry)
    document = {
        "schema": SCHEMA,
        "run": run_name,
        "reference": {"model": f"{run_name}/{model.name}", "made": made, "artifact": reference},
        "rows": rows,
        "context": CONTEXT,
        "files": judged,
    }
    write_with_digest(
        out / QUANTIZED_FILE, (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    )
    return document

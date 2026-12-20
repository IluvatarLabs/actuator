"""The measured cost of a structural cut, judged on the GGUF files themselves.

``actuator compress --prune-experts`` and ``--slice-mlp`` delete weights from a 16-bit GGUF. The
file they write is valid and loads, whatever the cut did to the model: one that keeps it and one
that wrecks it differ only in their numbers. So a cut is not handed back unmeasured. This module
scores the cut file against the file it was made from with the judge ``actuator export`` uses for
quantized files (:mod:`actuator.eval.quantized`) and its program, llama.cpp's ``llama-perplexity``
from Actuator's pinned release, in the two steps its README gives: the source's logits are saved
on held-out text with ``--kl-divergence-base``, then the cut file is read against them with
``--kl-divergence``. It reads what that tool prints: the mean KL divergence from the source per
token, how often the cut model still ranks the source's first token first, and both perplexities.

The text is held out. By default it is Actuator's built-in general text (:func:`default_judge_text`:
Actuator's general passages and its bundled sample questions and answers); a user whose importance
matrix was built from other text can name their own held-out rows with ``--judge-data``. The tool
reads the text as plain text (it does not parse special tokens), as the export judge does.

What the numbers mean, from cuts measured on real models (a 0.6B and a 1.7B dense model sliced, a
20B mixture-of-experts model pruned), each with an importance matrix unless said otherwise:

* at or under :data:`OK_KLD` (0.05) the cut costs about what a good 4-bit quantization costs on
  these models (0.02 to 0.05); a 4% narrower 0.6B model measured 0.036;
* above that and up to :data:`WRECK_KLD` (0.5) the model is *damaged*: it still writes sentences,
  but is measurably changed (a 0.6B model 17% narrower: 0.31, the source's first choice kept on
  76% of tokens, perplexity x1.27; a 1.7B model 12.5% narrower: 0.41, x1.40; half the experts
  removed from a 20B model: 0.18, kept on 78%);
* above :data:`WRECK_KLD` it is *wrecked* (half the experts of a 20B model chosen by weight size
  alone: 0.79, kept on 40%; a 0.6B model sliced by weight size alone: 6.8 to 10.7, its output was
  noise).

Stdlib on import; the tools run as programs.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal

__all__ = [
    "CONTEXT",
    "JudgeText",
    "OK_KLD",
    "WRECK_KLD",
    "classify_cut",
    "default_judge_text",
    "describe_cut",
    "judge_text_from_file",
    "measure_cut",
    "refuse_cut",
    "validate_max_kld",
]

OK_KLD = 0.05
"""Largest mean KL divergence from the source (per token, in nats) that a cut may measure and
still be called fine: the default ``--max-kld``, what a good 4-bit quantization costs."""

WRECK_KLD = 0.5
"""Above this mean KL divergence the cut model no longer agrees with its source's first choice on
most tokens: a wreck, whatever ``--max-kld`` says, never promoted."""

CONTEXT = 512
"""``llama-perplexity``'s window: it scores the second half of each one."""

_NOTHING = "Nothing was promoted"
"""How this judge's refusals end: the command deletes the cut it could not measure."""

_WHAT = "Measuring the cut model against its source"
"""The step's own name in its refusals about llama.cpp's programs."""

_SHORT = re.compile(r"you need at least (\d+) tokens.*?tokenizes to only (\d+) tokens", re.DOTALL)
_CHUNKS = re.compile(r"calculating perplexity over (\d+) chunks")

_NUMBER = r"(-?[\d.]+)"
_KLD = re.compile(rf"Mean\s+KLD:\s*{_NUMBER}(?:\s*\S+\s*{_NUMBER})?")
"""``Mean    KLD:   0.310599 ±   0.011864``: the mean and its uncertainty. The separator is any
one run of non-space characters: under a character set that cannot hold ``±`` the tool's output
is read with that sign replaced."""

_TOP = re.compile(rf"Same top p:\s*{_NUMBER}(?:\s*\S+\s*{_NUMBER})?")
"""``Same top p: 75.686 ± 0.776 %``: a percentage."""

_PPL_CUT = re.compile(r"Mean PPL\(Q\)\s*:\s*" + _NUMBER)
_PPL_SOURCE = re.compile(r"Mean PPL\(base\)\s*:\s*" + _NUMBER)

CutState = Literal["ok", "damaged", "wrecked"]


@dataclass(frozen=True)
class JudgeText:
    """The held-out text a cut is measured on, and where it came from (the receipt says both)."""

    text: str
    source: str


def _retention_text() -> str:
    """The held-out general text cuts are scored on by default: Actuator's built-in general
    passages and the bundled sample questions with their answers, one passage per paragraph."""
    from importlib import resources

    try:
        from actuator.actuators.dynamic_gguf import (
            DEFAULT_GENERAL_CALIBRATION_TEXTS as general_texts,
        )
    except ImportError:
        from actuator.actuators._calibration import (
            BUILTIN_GENERAL_ANCHORS as general_texts,
        )

    passages = [str(t).strip() for t in general_texts if str(t).strip()]
    from actuator.data.jsonl import iter_jsonl_lines

    sample = resources.files("actuator.examples") / "tiny-sft.jsonl"
    for line in iter_jsonl_lines(sample.read_text(encoding="utf-8")):
        row = json.loads(line)
        passages.append(f"{row['prompt']}\n{row['completion']}")
    return "\n\n".join(passages) + "\n"


def _tools_release() -> str:
    from actuator.actuators._gguf_tools import LLAMA_CPP

    return LLAMA_CPP


def _exe(bin_dir: Path, name: str) -> str:
    return str(bin_dir / (f"{name}.exe" if os.name == "nt" else name))


def _tools_bin(
    programs: Sequence[str] = ("llama-perplexity",),
    *,
    what: str = _WHAT,
    nothing: str = _NOTHING,
    when_missing: str = "; run once online so Actuator can fetch them, or pass --allow-unverified.",
) -> Path:
    """The pinned llama.cpp programs folder holding ``programs``, fetched (checked) when missing
    and online."""
    from actuator.actuators import _gguf_tools

    try:
        _gguf_tools.ensure_tools(need_quantize=True, need_converter=False)
    except OSError as exc:
        raise ActuatorRefusal(
            f"{what} runs llama.cpp's own programs, and fetching them failed: "
            f"{exc}. {nothing}.",
            code="export_tools_missing",
        ) from None
    root = _gguf_tools.locate_tools(need_perplexity=True)
    missing = [n for n in programs if not _gguf_tools._has_program(root, n)]
    if missing:
        raise ActuatorRefusal(
            f"{what} runs llama.cpp's {' and '.join(missing)} from release "
            f"{_gguf_tools.LLAMA_CPP}, and they are not in {root / 'bin'}. {nothing}"
            f"{when_missing}",
            code="export_tools_missing",
            facts={"path": str(root / "bin"), "missing": missing},
        )
    return root / "bin"


def _run_tool(cmd: list[str], cwd: Path, log: Path, nothing: str = _NOTHING) -> str:
    """Run one of llama.cpp's programs in the empty folder ``cwd``, append its command line and
    output to ``log``, and refuse in one sentence when it fails (ending ``nothing``)."""
    done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace", check=False)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"$ {' '.join(cmd)}\n{done.stdout}{done.stderr}")
    if done.returncode != 0:
        raise ActuatorRefusal(
            f"llama.cpp's {Path(cmd[0]).name} stopped with an error (exit {done.returncode}); "
            f"its output is in {log}. {nothing}."
        )
    return done.stdout + "\n" + done.stderr


def default_judge_text() -> JudgeText:
    """Actuator's built-in general text: its general passages and the bundled sample questions
    with their answers."""
    return JudgeText(
        text=_retention_text(),
        source=(
            "Actuator's built-in general text (its general passages and its bundled sample "
            "questions and answers)"
        ),
    )


def judge_text_from_file(path: str | Path) -> JudgeText:
    """The text of a file the user names as held out: a ``.txt`` file as it is; the rows of a
    ``.json`` or ``.jsonl`` file as plain text, each what it asks and its own answer
    (:func:`actuator.eval.heldout.row_text`, the text the export judge scores), at most
    ``heldout.MAX_ROWS`` of them. It should be text the importance matrix was not built from."""
    from actuator.eval import heldout

    src = Path(path).expanduser()
    if not src.is_file():
        raise ActuatorRefusal(
            f"--judge-data file not found: {src}. Nothing was written.",
            code="incompatible_block",
            facts={"path": str(src)},
        )
    if src.suffix.lower() not in (".json", ".jsonl"):
        return JudgeText(text=src.read_text(encoding="utf-8"), source=f"the text of {src.name}")
    try:
        if src.suffix.lower() == ".jsonl":
            from actuator.data.jsonl import iter_jsonl_lines

            rows: list[Any] = [
                json.loads(line)
                for line in iter_jsonl_lines(src.read_text(encoding="utf-8"))
            ]
        else:
            loaded = json.loads(src.read_text(encoding="utf-8"))
            rows = loaded if isinstance(loaded, list) else [loaded]
    except ValueError as exc:
        raise ActuatorRefusal(
            f"--judge-data {src} is not JSON I can read: {exc}. Nothing was written.",
            code="incompatible_block",
            facts={"path": str(src)},
        ) from None
    texts = [
        heldout.row_text(row)
        for row in rows[: heldout.MAX_ROWS]
        if isinstance(row, Mapping)
    ]
    texts = [text for text in texts if text.strip()]
    if not texts:
        raise ActuatorRefusal(
            f"--judge-data {src} holds no text a cut can be measured on: give rows with a prompt "
            f"and an answer, a text field, or messages, or a plain .txt file. Nothing was written.",
            code="columns_unknown",
            facts={"path": str(src), "rows": len(rows)},
        )
    return JudgeText(
        text="\n\n".join(texts) + "\n",
        source=f"{len(texts)} rows of {src.name}, as plain text",
    )


def validate_max_kld(value: Any) -> float:
    """``--max-kld``: a positive number no larger than :data:`WRECK_KLD`."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ActuatorRefusal(
            f"--max-kld must be a positive number, got {value!r}. Nothing was written.",
            code="incompatible_block",
            facts={"max_kld": str(value)},
        )
    if value > WRECK_KLD:
        raise ActuatorRefusal(
            f"--max-kld must be at most {WRECK_KLD:g}: a cut measuring above {WRECK_KLD:g} no "
            f"longer agrees with its source's first choice on most tokens, so it is a wreck and "
            f"is never promoted, whatever --max-kld says. Nothing was written.",
            code="incompatible_block",
            facts={"max_kld": value, "largest": WRECK_KLD},
        )
    return float(value)


def measure_cut(
    src_gguf: str | Path,
    dst_gguf: str | Path,
    judged: JudgeText,
    *,
    work_dir: str | Path,
    log: str | Path,
    say: Callable[[str], None] | None = None,
    tools_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Measure the cut file ``dst_gguf`` against ``src_gguf``, the file it was made from, on the
    held-out text ``judged``: ``llama-perplexity`` saves the source's logits, then reads the cut
    against them (the export judge's two steps, its 512-token window). The programs start in an
    empty folder in ``work_dir`` and their output is appended to ``log``. Refuses in one plain
    sentence when it cannot measure (the text is too short, a program fails or prints no
    comparison), ending ``Nothing was promoted``: the caller deletes the unmeasured cut. Returns
    what was measured, for the receipt: ``text`` (where the held-out text came from), ``tool``,
    ``context``, ``scored_tokens``, ``kld_mean`` and ``kld_uncertainty`` (mean KL divergence from
    the source per token),
    ``top_token_agreement`` (the share of tokens where the cut ranks the source's first token
    first) and its uncertainty, ``perplexity_source`` and ``perplexity_cut``."""
    src, cut = Path(src_gguf).absolute(), Path(dst_gguf).absolute()
    speak = say or (lambda _line: None)
    if tools_dir is not None and Path(_exe(Path(tools_dir) / "bin", "llama-perplexity")).is_file():
        bin_dir = (Path(tools_dir) / "bin").absolute()
    else:
        bin_dir = _tools_bin(
            ("llama-perplexity",),
            what=_WHAT,
            nothing=_NOTHING,
            when_missing="; run once online so Actuator can fetch them, or pass --allow-unverified.",
        )
    perplexity = _exe(bin_dir, "llama-perplexity")
    log_path = Path(log).absolute()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    work_root = Path(work_dir).absolute()
    with tempfile.TemporaryDirectory(prefix=".actuator-judge-", dir=work_root) as staging:
        started = Path(staging) / "tools"  # where the programs start: an empty folder
        started.mkdir()
        corpus = Path(staging) / "held-out.txt"
        corpus.write_text(judged.text, encoding="utf-8")
        logits = Path(staging) / "source.kld"
        speak("measuring the source on the held-out text (llama-perplexity)")
        saved = _run_tool(
            [
                perplexity,
                "-m",
                str(src),
                "-f",
                str(corpus),
                "-c",
                str(CONTEXT),
                "--kl-divergence-base",
                str(logits),
            ],
            started,
            log_path,
            _NOTHING,
        )
        # Too little text is told apart from a program's failure: llama-perplexity then says so
        # and exits 0, leaving the logits file with its header alone.
        short = _SHORT.search(saved)
        if short or not logits.is_file() or logits.stat().st_size <= 12:
            need, have = (
                (int(short.group(1)), int(short.group(2))) if short else (2 * CONTEXT, None)
            )
            raise ActuatorRefusal(
                f"Measuring a cut against its source needs at least {need:,} tokens of held-out "
                f"text, and {judged.source} holds "
                + (
                    f"only {have:,}. {_NOTHING}."
                    if short
                    else f"fewer; the tool's output is in {log_path}. {_NOTHING}."
                ),
                code="incompatible_block",
                facts={"needed": need, "tokens": have},
            )
        chunks = _CHUNKS.search(saved)
        speak("measuring the cut model against it (llama-perplexity)")
        output = _run_tool(
            [
                perplexity,
                "-m",
                str(cut),
                "--kl-divergence-base",
                str(logits),
                "--kl-divergence",
            ],
            started,
            log_path,
            _NOTHING,
        )
    found = {
        "kld_mean": _KLD.search(output),
        "top_token_agreement": _TOP.search(output),
        "perplexity_cut": _PPL_CUT.search(output),
        "perplexity_source": _PPL_SOURCE.search(output),
    }
    if not all(match is not None for match in found.values()):
        raise ActuatorRefusal(
            f"llama.cpp's llama-perplexity printed no comparison for {cut.name}; its output is "
            f"in {log_path}. {_NOTHING}.",
            code="export_tools_missing",
            facts={"path": str(cut)},
        )
    kld, top = found["kld_mean"], found["top_token_agreement"]
    assert kld is not None and top is not None
    cut_ppl, source_ppl = found["perplexity_cut"], found["perplexity_source"]
    assert cut_ppl is not None and source_ppl is not None
    return {
        "source": "measured",
        "text": judged.source,
        "tool": f"llama.cpp {_tools_release()} llama-perplexity",
        "context": CONTEXT,
        "scored_tokens": (
            int(chunks.group(1)) * (CONTEXT - 1 - CONTEXT // 2) if chunks else None
        ),
        "kld_mean": float(kld.group(1)),
        "kld_uncertainty": float(kld.group(2)) if kld.group(2) is not None else None,
        "top_token_agreement": float(top.group(1)) / 100.0,
        "top_token_agreement_uncertainty": (
            float(top.group(2)) / 100.0 if top.group(2) is not None else None
        ),
        "perplexity_cut": float(cut_ppl.group(1)),
        "perplexity_source": float(source_ppl.group(1)),
    }


def classify_cut(measured: Mapping[str, Any], *, max_kld: float = OK_KLD) -> CutState:
    """``ok`` at or under ``max_kld``; ``damaged`` above it up to :data:`WRECK_KLD`; ``wrecked``
    above that."""
    kld = float(measured["kld_mean"])
    if not math.isfinite(kld):
        raise ActuatorRefusal(
            f"The cut measured a divergence of {measured['kld_mean']!r} from its source, which "
            f"is no number to judge. {_NOTHING}.",
            code="incompatible_block",
            facts={"kld_mean": measured["kld_mean"]},
        )
    if kld <= max_kld:
        return "ok"
    return "damaged" if kld <= WRECK_KLD else "wrecked"


def describe_cut(measured: Mapping[str, Any]) -> str:
    """What was measured, in one line: the divergence, the share of the source's first choices
    kept, and the perplexities on the held-out text."""
    tokens = measured.get("scored_tokens")
    where = f"on {int(tokens):,} held-out tokens" if tokens else "on the held-out text"
    source_ppl, cut_ppl = float(measured["perplexity_source"]), float(measured["perplexity_cut"])
    ratio = f"x{cut_ppl / source_ppl:.2f}" if source_ppl > 0 else "not comparable"
    return (
        f"divergence from the source {float(measured['kld_mean']):.3g} {where}, the source's "
        f"first choice kept on {100.0 * float(measured['top_token_agreement']):.1f}% of tokens, "
        f"perplexity {source_ppl:.3g} -> {cut_ppl:.3g} ({ratio})"
    )


def refuse_cut(
    measured: Mapping[str, Any],
    *,
    state: CutState,
    max_kld: float = OK_KLD,
    receipt_path: str | Path | None = None,
    has_imatrix: bool = True,
) -> ActuatorRefusal:
    """Build the refusal raised when a structural cut measures ``damaged`` or ``wrecked``."""
    summary = describe_cut(measured)
    kld = float(measured["kld_mean"])
    im_hint = "" if has_imatrix else " pass --imatrix IMATRIX.gguf calibrated on representative text,"
    recorded = f" Numbers were recorded in {receipt_path}." if receipt_path is not None else ""
    if state == "wrecked":
        message = (
            f"Refusing a wrecked structural cut ({summary}): mean KLD {kld:.4g} exceeds the "
            f"wreck ceiling ({WRECK_KLD:g}). Remedy: keep more experts (--prune-experts) or a "
            f"wider MLP (--slice-mlp),{im_hint} or pass --allow-unverified explicitly if you "
            f"really want an unverified file.{recorded} {_NOTHING}."
        )
    else:
        message = (
            f"Refusing a damaged structural cut ({summary}): mean KLD {kld:.4g} exceeds "
            f"--max-kld {max_kld:g}. Remedy: keep more experts (--prune-experts) or a wider MLP "
            f"(--slice-mlp),{im_hint} raise --max-kld (up to {WRECK_KLD:g}) if you accept this "
            f"degradation, or pass --allow-unverified explicitly.{recorded} {_NOTHING}."
        )
    return ActuatorRefusal(
        message,
        code="refused",
        facts={
            "state": state,
            "kld_mean": kld,
            "max_kld": max_kld,
            "wreck_kld": WRECK_KLD,
            "top_token_agreement": float(measured["top_token_agreement"]),
            "perplexity_source": float(measured["perplexity_source"]),
            "perplexity_cut": float(measured["perplexity_cut"]),
            "receipt_path": str(receipt_path) if receipt_path is not None else None,
        },
    )

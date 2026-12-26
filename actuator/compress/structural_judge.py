"""How far a GGUF's predictions are from its source's, measured by llama-perplexity, and whether a
structural cut (pruned experts, narrower MLPs) is close enough to keep."""

from __future__ import annotations

import json
import math
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.data.jsonl import read_records
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import iter_jsonl_text

OK_KLD = 0.05
WRECK_KLD = 0.5
CONTEXT = 512
_NOTHING = "Nothing was promoted"
_CHUNKS = re.compile(r"calculating perplexity over (\d+) chunks")
_PERPLEXITIES = {
    "perplexity_cut": re.compile(r"Mean PPL\(Q\)\s*:\s*(-?[\d.]+)"),
    "perplexity_source": re.compile(r"Mean PPL\(base\)\s*:\s*(-?[\d.]+)"),
}
CutState = Literal["ok", "damaged", "wrecked"]


@dataclass(frozen=True)
class JudgeText:
    text: str
    source: str


def keep_source(
    source: Path,
    text: Path,
    folder: Path,
    *,
    log: Path | None,
    tools: Path | None = None,
    chunks: int | None = None,
) -> Any:
    """``source``'s token probabilities on ``text``, kept by llama-perplexity (``SavedLogits``)."""
    from actuator.actuators._gguf_tools import resolve
    from actuator.eval.quantized._backend_gguf import SavedLogits

    then = f" {_NOTHING}; run once online or pass --allow-unverified."
    tool = resolve("llama-perplexity", tools, fetch=True, then=then)
    assert tool is not None
    limit = ("--chunks", str(chunks)) if chunks is not None else ()
    saved = SavedLogits(tool, source, text, *limit, context=CONTEXT, folder=folder, log=log)
    if saved.needed is not None:
        raise ActuatorRefusal(
            f"Measuring a cut needs at least {saved.needed:,} tokens. {_NOTHING}.",
            code="incompatible_block",
        )
    return saved


def compare_to_source(
    saved: Any, candidate: Path, *needed: str, flags: Sequence[str] = ()
) -> dict[str, float | None]:
    """llama-perplexity's statistics for ``candidate`` against the kept source."""
    from actuator.eval.quantized._backend_gguf import STATISTICS

    stats = saved.compare(candidate, *flags, patterns={**STATISTICS, **_PERPLEXITIES})
    if any(stats[name] is None for name in ("kld_mean", *needed)):
        raise ActuatorRefusal(
            f"llama-perplexity printed no comparison for {candidate.name}. {_NOTHING}.",
            code="export_tools_missing",
        )
    return stats


def judge_text(path: str | Path | None = None) -> JudgeText:
    """The text a cut is judged on: that of ``path``, else Actuator's own."""
    if path is None:
        from importlib import resources

        from actuator.actuators._calibration import BUILTIN_GENERAL_ANCHORS

        sample = (resources.files("actuator.examples") / "tiny-sft.jsonl").read_text("utf-8")
        rows = map(json.loads, iter_jsonl_text(sample))
        passages = [*BUILTIN_GENERAL_ANCHORS, *(f"{r['prompt']}\n{r['completion']}" for r in rows)]
        return JudgeText(
            "\n\n".join(passages) + "\n",
            "Actuator's built-in general text (passages and sample Q&A)",
        )
    file = Path(path).expanduser()
    if not file.is_file():
        raise ActuatorRefusal(f"--judge-data file not found: {file}.", code="incompatible_block")
    if file.suffix.lower() not in (".json", ".jsonl"):
        return JudgeText(file.read_text("utf-8"), f"the text of {file.name}")
    from actuator.eval import heldout

    rows = read_records(
        file,
        single=True,
        error=lambda what: ActuatorRefusal(f"--judge-data {what}", code="incompatible_block"),
    )
    kept = (r for r in rows[: heldout.MAX_ROWS] if isinstance(r, Mapping))
    texts = [t for t in map(heldout.row_text, kept) if t.strip()]
    if not texts:
        raise ActuatorRefusal(
            f"--judge-data {file} holds no scorable text.", code="columns_unknown"
        )
    return JudgeText("\n\n".join(texts) + "\n", f"{len(texts)} rows of {file.name}, as plain text")


def validate_max_kld(value: Any) -> float:
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not number or not 0 < value <= WRECK_KLD:
        raise ActuatorRefusal(
            f"--max-kld must be in (0, {WRECK_KLD:g}], got {value!r}.", code="incompatible_block"
        )
    return float(value)


def judge_cut(
    source: Path,
    cut: Path,
    text: JudgeText | None,
    *,
    max_kld: float,
    work_dir: str | Path,
    log: str | Path,
    quiet: bool = False,
    tools_dir: str | Path | None = None,
) -> dict[str, Any]:
    """The verdict on a cut model against its source; without ``text`` it stays unverified."""
    verdict: dict[str, Any] = {"max_kld": max_kld, "wreck_kld": WRECK_KLD}
    if text is None:
        return verdict | {
            "state": "unverified",
            "measured": None,
            "summary": "Structural cut judge bypassed via --allow-unverified.",
        }
    from actuator.actuators._gguf_tools import LLAMA_CPP

    log_path = Path(log).absolute()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tools = Path(tools_dir) if tools_dir else None
    with tempfile.TemporaryDirectory(prefix=".actuator-judge-", dir=work_dir) as scratch:
        folder = Path(scratch).absolute()
        held_file = folder / "held-out.txt"
        held_file.write_text(text.text, encoding="utf-8")
        if not quiet:
            print(
                "  measuring the source on the held-out text (llama-perplexity)",
                file=sys.stderr,
                flush=True,
            )
        saved = keep_source(Path(source), held_file, folder, log=log_path, tools=tools)
        if not quiet:
            print(
                "  measuring the cut model against it (llama-perplexity)",
                file=sys.stderr,
                flush=True,
            )
        stats = compare_to_source(saved, Path(cut), "top_token_agreement", *_PERPLEXITIES)
    chunks = _CHUNKS.search(saved.said)
    tokens = int(chunks[1]) * (CONTEXT - 1 - CONTEXT // 2) if chunks else None
    measured = {
        "source": "measured",
        "text": text.source,
        "tool": f"llama.cpp {LLAMA_CPP} llama-perplexity",
        "context": CONTEXT,
        "scored_tokens": tokens,
        "kld_mean": stats["kld_mean"],
        "kld_uncertainty": stats["kld_stderr"],
        "top_token_agreement": stats["top_token_agreement"],
        "top_token_agreement_uncertainty": stats["top_token_agreement_stderr"],
        **{name: stats[name] for name in _PERPLEXITIES},
    }
    kld = float(measured["kld_mean"])
    if not math.isfinite(kld):
        raise ActuatorRefusal(
            f"Non-finite KLD {measured['kld_mean']!r}. {_NOTHING}.", code="incompatible_block"
        )
    state: CutState = "ok" if kld <= max_kld else ("damaged" if kld <= WRECK_KLD else "wrecked")
    where = f"on {int(tokens):,} held-out tokens" if tokens else "on the held-out text"
    before = float(measured["perplexity_source"])
    after = float(measured["perplexity_cut"])
    ratio = f"x{after / before:.2f}" if before > 0 else "n/a"
    summary = (
        f"divergence {kld:.3g} {where}, top-1 kept {100.0 * float(measured['top_token_agreement']):.1f}%, "
        f"ppl {before:.3g} -> {after:.3g} ({ratio})"
    )
    return verdict | {"state": state, "measured": measured, "summary": summary}


def refuse_cut(
    verdict: Mapping[str, Any], *, receipt_path: str | Path | None = None, has_imatrix: bool = True
) -> ActuatorRefusal:
    state = verdict["state"]
    measured = verdict["measured"]
    max_kld = verdict["max_kld"]
    kld = float(measured["kld_mean"])
    limit = f"wreck ceiling ({WRECK_KLD:g})" if state == "wrecked" else f"--max-kld {max_kld:g}"
    matrix = "" if has_imatrix else " pass --imatrix,"
    recorded = f" Recorded in {receipt_path}." if receipt_path is not None else ""
    kept = ("top_token_agreement", *_PERPLEXITIES)
    return ActuatorRefusal(
        f"Refusing {state} structural cut ({verdict['summary']}): "
        f"KLD {kld:.4g} > {limit}.{matrix}{recorded} {_NOTHING}.",
        code="refused",
        facts={
            "state": state,
            "kld_mean": kld,
            "max_kld": max_kld,
            "wreck_kld": WRECK_KLD,
            **{name: float(measured[name]) for name in kept},
            "receipt_path": str(receipt_path) if receipt_path else None,
        },
    )

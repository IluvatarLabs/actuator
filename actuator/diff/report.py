"""Digest-verified model-diff reports (``actuator.diff/v1``) and their terminal summary."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.audit.evidence import digest_problems, write_with_digest
from actuator.io.atomic import read_json

DIFF_SCHEMA = "actuator.diff/v1"
DIFF_FILENAME = "diff.json"


def write_diff_report(report: Mapping[str, Any], path: Path) -> dict[str, Any]:
    """Write ``report`` with its ``.sha256`` file, and return it as written."""
    doc = {"schema": DIFF_SCHEMA, **report}
    text = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_with_digest(path, text.encode())
    return json.loads(text)


def diff_report_problems(path: Path) -> list[str]:
    """What is wrong with a report on disk: unreadable, changed since it was written, or no diff.
    One written before carries a second digest inside, which is not needed to read it."""
    doc = read_json(path)
    if not isinstance(doc, Mapping):
        return [f"{path.name}: unreadable JSON"]
    problems = digest_problems(path)
    if doc.get("schema") != DIFF_SCHEMA:
        problems.append(f"schema mismatch: expected {DIFF_SCHEMA!r}, found {doc.get('schema')!r}")
    return problems


def _num(val: Any, fmt: str = ".4f") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return format(val, fmt)
    return "n/a"


def _token(item: Mapping[str, Any]) -> str:
    return repr(str(item.get("token", "")))[:16]


def _shifts(items: Sequence[Mapping[str, Any]]) -> str:
    shown = [f"{_token(i)} ({_num(i.get('delta_prob'), '+.2f')})" for i in items[:2]]
    return ", ".join(shown) or "none"


def _row(label: str, value: Any) -> str:
    return f"  {label:<26} {value}"


def _token_lines(tok: Mapping[str, Any]) -> list[str]:
    kl = f"mean {_num(tok.get('mean_kl'))} · p95 {_num(tok.get('p95_kl'))}"
    dlogp = _num(tok.get("mean_delta_logp"), "+.4f")
    entropy = _num(tok.get("mean_entropy_shift"), "+.4f")
    lines = [
        _row("forward KL (base||trained)", f"{kl} · max {_num(tok.get('max_kl'))}"),
        _row("delta logp / entropy", f"{dlogp} / {entropy} ({tok.get('n_tokens', 0)} tok)"),
    ]
    eos = tok.get("eos_spotlight")
    if isinstance(eos, Mapping):
        before = _num(eos.get("mean_p_base"), ".3f")
        lines.append(_row("EOS prob", f"{before} -> {_num(eos.get('mean_p_trained'), '.3f')}"))
        if eos.get("eos_collapse_detected"):
            lines.append(f"  ! EOS COLLAPSE: {eos.get('reason')}")
    for e in (tok.get("top_drifted_positions") or ())[:5]:
        where = f"ex{e.get('example_index', 0)}@{e.get('position', 0)}"
        moved = f"+{_shifts(e.get('promoted') or ())} | -{_shifts(e.get('demoted') or ())}"
        lines.append(f"    {where} {_token(e)} KL={_num(e.get('kl'), '.3f')} {moved}")
    return lines


def _layer_lines(lay: Mapping[str, Any]) -> list[str]:
    drift = f"mean L2 {_num(lay.get('mean_relative_l2_shift'))}"
    cosine = f"min cos {_num(lay.get('min_cosine_similarity'))}"
    lines = [_row("layers scanned", f"{lay.get('n_layers', 0)} · {drift} · {cosine}")]
    top = [
        f"L{i['layer_index']}({_num(i.get('relative_l2_shift'), '.3f')})"
        for i in (lay.get("most_drifted_layers") or ())[:5]
    ]
    return [*lines, _row("most drifted", "; ".join(top))] if top else lines


def _lora_lines(lora: Mapping[str, Any]) -> list[str]:
    ranks = f"r={lora.get('nominal_rank')} · eff={_num(lora.get('mean_effective_rank'), '.2f')}"
    frob = f"mean {_num(lora.get('mean_delta_frobenius'))}"
    lines = [
        _row("modules / eff rank", f"{lora.get('n_modules', 0)} · {ranks}"),
        _row("delta Frobenius", f"{frob} · ratio {_num(lora.get('mean_frobenius_ratio'))}"),
    ]
    total = lora.get("total_intruder_dimensions")
    if total is not None:
        mean = _num(lora.get("mean_intruder_dimensions"), ".2f")
        lines.append(_row("intruder dims", f"total {total} (mean {mean})"))
        if lora.get("high_forgetting_risk"):
            lines.append(f"  ! HIGH FORGETTING RISK: {lora.get('forgetting_risk_reason')}")
    return lines


def _concept_lines(con: Mapping[str, Any]) -> list[str]:
    lines = []
    for a in con.get("axes") or ():
        ci = a.get("bootstrap_ci")
        span = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if isinstance(ci, list) and len(ci) == 2 else "n/a"
        verdict = f"{a.get('direction')}{'*' if a.get('significant') else ''}"
        shift = f"delta {_num(a.get('delta_proj'), '+.4f')} CI {span} [{verdict}]"
        lines.append(_row(f"{a.get('name')} (L{a.get('layer_index')})", shift))
    return lines


_SECTIONS = (
    ("TOKEN KL & LOGIT SHIFT", "tokens", _token_lines),
    ("LAYER ACTIVATION DRIFT", "layers", _layer_lines),
    ("LORA SPECTRAL PROFILE", "lora_spectrum", _lora_lines),
    ("CONCEPT PROJECTION SHIFTS", "concepts", _concept_lines),
)


def format_diff_summary(report: Mapping[str, Any]) -> str:
    rule = "=" * 78
    lines = [rule, "  Actuator — model diff", rule]
    for label, key in (("artifact", "artifact"), ("against (base)", "base"), ("mode", "mode")):
        lines.append(_row(label, report.get(key, "unknown")))
    if report.get("data_source") is not None:
        data = f"{report['data_source']} ({report.get('n_examples', 0)} examples)"
        lines.append(_row("data", data))
    if isinstance(report.get("elapsed_seconds"), (int, float)):
        lines.append(_row("elapsed", f"{report['elapsed_seconds']:.2f}s"))
    if report.get("warnings"):
        lines += ["\n  WARNINGS", *(f"  ! {w}" for w in report["warnings"])]
    for title, key, body in _SECTIONS:
        block = report.get(key)
        if isinstance(block, Mapping):
            lines.append(f"\n  {title}")
            if block.get("available") is False:
                lines.append(_row("status", f"unavailable ({block.get('reason', 'unknown')})"))
            else:
                lines += body(block)
    return "\n".join([*lines, rule])

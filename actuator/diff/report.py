"""Deterministic, digest-verified model-diff reports (``actuator.diff/v1``).

Pure stdlib: reading, verifying, and rendering a ``diff.json`` report works on
any machine without PyTorch or any ML stack installed.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.audit.evidence import digest_bytes, digest_problems
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_bytes

__all__ = [
    "DIFF_FILENAME",
    "DIFF_SCHEMA",
    "compute_report_digest",
    "format_diff_summary",
    "read_diff_report",
    "sign_diff_report",
    "verify_diff_report",
    "write_diff_report",
]

DIFF_SCHEMA = "actuator.diff/v1"
DIFF_FILENAME = "diff.json"
_WIDTH = 78
_HEX_CHARS = frozenset("0123456789abcdef")


def _assert_finite(value: Any, path: str = "$") -> None:
    """Refuse NaN/Inf floats before serializing so diff JSON stays strictly valid."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {path}: {value!r}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")


def _is_canonical_sha256(value: Any) -> bool:
    if not isinstance(value, str) or not value.startswith("sha256:"):
        return False
    hex_part = value.removeprefix("sha256:")
    return len(hex_part) == 64 and all(ch in _HEX_CHARS for ch in hex_part)


def compute_report_digest(report: Mapping[str, Any]) -> str:
    """Compute canonical ``sha256:<hex>`` digest over ``report`` excluding ``sha256``."""
    payload = {key: value for key, value in report.items() if key != "sha256"}
    _assert_finite(payload)
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


def sign_diff_report(report_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``report_dict`` stamped with ``schema`` and canonical ``sha256``."""
    signed = {key: value for key, value in report_dict.items() if key != "sha256"}
    signed.setdefault("schema", DIFF_SCHEMA)
    if signed["schema"] != DIFF_SCHEMA:
        raise ValueError(f"expected schema {DIFF_SCHEMA!r}, got {signed['schema']!r}")
    signed["sha256"] = compute_report_digest(signed)
    return signed


def write_diff_report(report_dict: Mapping[str, Any], out_path: str | Path) -> Path:
    """Sign ``report_dict`` with canonical ``sha256`` and write it atomically."""
    target = Path(out_path)
    if target.is_dir() or (not target.exists() and target.suffix.lower() != ".json"):
        target = target / DIFF_FILENAME
    signed = sign_diff_report(report_dict)
    payload = (
        json.dumps(signed, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    digest_line = f"{digest_bytes(payload).removeprefix('sha256:')}  {target.name}\n".encode()
    atomic_write_bytes(target.with_name(target.name + ".sha256"), digest_line)
    atomic_write_bytes(target, payload)
    return target


def read_diff_report(path: str | Path) -> dict[str, Any]:
    """Read a ``diff.json`` file (or ``<dir>/diff.json``) and validate its schema."""
    target = Path(path)
    if target.is_dir():
        target = target / DIFF_FILENAME
    if not target.is_file():
        raise ActuatorRefusal(f"No model diff report found at {target}. Run `actuator diff` first.")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(f"Could not read diff report at {target}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ActuatorRefusal(f"Diff report at {target} must be a JSON object.")
    schema = raw.get("schema")
    if schema != DIFF_SCHEMA:
        raise ActuatorRefusal(f"{target} declares schema {schema!r}; expected {DIFF_SCHEMA!r}.")
    return raw


def verify_diff_report(path_or_dict: str | Path | Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Verify schema, embedded canonical ``sha256`` digest, and optional ``.sha256`` digest file."""
    problems: list[str] = []
    file_path: Path | None = None
    if isinstance(path_or_dict, Mapping):
        document: Mapping[str, Any] = path_or_dict
    else:
        target = Path(path_or_dict)
        if target.is_dir():
            target = target / DIFF_FILENAME
        file_path = target
        if not target.is_file():
            return False, [f"{target}: missing diff report"]
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return False, [f"{target.name}: unreadable JSON ({exc})"]
        if not isinstance(loaded, Mapping):
            return False, [f"{target.name}: top-level JSON value must be an object"]
        document = loaded

    if document.get("schema") != DIFF_SCHEMA:
        problems.append(
            f"schema mismatch: expected {DIFF_SCHEMA!r}, found {document.get('schema')!r}"
        )

    recorded = document.get("sha256")
    if not _is_canonical_sha256(recorded):
        problems.append("sha256: missing or malformed canonical sha256 digest")
    else:
        try:
            computed = compute_report_digest(document)
        except (TypeError, ValueError) as exc:
            problems.append(f"payload could not be canonicalized ({exc})")
        else:
            if computed != recorded:
                problems.append(f"sha256 mismatch: recorded {recorded}, computed {computed}")

    if file_path is not None and file_path.with_name(file_path.name + ".sha256").is_file():
        problems.extend(digest_problems(file_path))
    return not problems, problems


def _row(label: str, value: object, *, indent: int = 2) -> str:
    return f"{' ' * indent}{label:<{28 - indent}} {value}"


def _fmt_num(value: Any, fmt: str = ".4f", missing: str = "n/a") -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return format(value, fmt)
    return missing


def _clip_token(text: Any, limit: int = 24) -> str:
    raw = repr(str("" if text is None else text))
    return raw if len(raw) <= limit else raw[: limit - 1] + "…"


def _format_token_shifts(items: Sequence[Mapping[str, Any]], limit: int = 3) -> str:
    parts = [
        f"{_clip_token(item.get('token', ''), limit=18)} ({dp:+.2f})"
        if isinstance(dp := item.get("delta_prob"), (int, float)) and math.isfinite(dp)
        else _clip_token(item.get("token", ""), limit=18)
        for item in items[:limit]
    ]
    return ", ".join(parts) if parts else "none"


def _append_tokens_section(lines: list[str], tokens: Mapping[str, Any]) -> None:
    lines.append("\n  TOKEN KL & LOGIT SHIFT")
    if tokens.get("available") is False:
        lines.append(_row("status", f"unavailable ({tokens.get('reason', 'unknown')})"))
        return
    lines.append(
        _row(
            "forward KL (base||trained)",
            f"mean {_fmt_num(tokens.get('mean_kl'))}  ·  p95 {_fmt_num(tokens.get('p95_kl'))}  ·  "
            f"max {_fmt_num(tokens.get('max_kl'))}",
        )
    )
    lines.append(
        _row(
            "delta log-prob / entropy",
            f"mean delta_logp {_fmt_num(tokens.get('mean_delta_logp'), '+.4f')}  ·  "
            f"mean delta_H {_fmt_num(tokens.get('mean_entropy_shift'), '+.4f')}  "
            f"({tokens.get('n_tokens', 0)} tokens)",
        )
    )
    eos = tokens.get("eos_spotlight")
    if isinstance(eos, Mapping):
        lines.append(
            _row(
                "EOS prob at answer end",
                f"{_fmt_num(eos.get('mean_p_base'), '.3f')} -> {_fmt_num(eos.get('mean_p_trained'), '.3f')} "
                f"({_fmt_num(eos.get('mean_delta_p_eos'), '+.3f')}) over {eos.get('n_positions', 0)} position(s)",
            )
        )
        if eos.get("eos_collapse_detected"):
            reason = eos.get("reason") or "EOS probability plunged at end-of-answer positions"
            lines.append(f"  ! EOS COLLAPSE DETECTED: {reason}")
    top_pos = list(tokens.get("top_drifted_positions") or ())
    if top_pos:
        lines.append("  Top drifted tokens:")
        for entry in top_pos[:5]:
            tok = _clip_token(entry.get("token", ""), limit=18)
            lines.append(
                f"    ex {entry.get('example_index', 0)} pos {entry.get('position', 0)}: {tok}  "
                f"KL={_fmt_num(entry.get('kl'), '.3f')}  dlogp={_fmt_num(entry.get('delta_logp'), '+.3f')}"
            )
            lines.append(
                f"      +promoted: {_format_token_shifts(entry.get('promoted') or (), limit=2)}  |  "
                f"-demoted: {_format_token_shifts(entry.get('demoted') or (), limit=2)}"
            )


def _append_lora_section(lines: list[str], lora: Mapping[str, Any]) -> None:
    lines.append("\n  LORA SPECTRAL & INTRUDER-DIMENSION PROFILE")
    if lora.get("available") is False:
        lines.append(_row("status", f"unavailable ({lora.get('reason', 'unknown')})"))
        return
    lines.append(
        _row(
            "adapted modules",
            f"{lora.get('n_modules', 0)}  ·  nominal rank {lora.get('nominal_rank', 'n/a')}  ·  "
            f"mean eff. rank {_fmt_num(lora.get('mean_effective_rank'), '.2f')}",
        )
    )
    frob_ratio = lora.get("mean_frobenius_ratio")
    frob_str = (
        f"mean ratio {_fmt_num(frob_ratio, '.4f')}"
        if frob_ratio is not None
        else "ratio n/a (base weights not loaded)"
    )
    lines.append(
        _row(
            "delta Frobenius norm",
            f"mean {_fmt_num(lora.get('mean_delta_frobenius'), '.4f')}  ·  {frob_str}",
        )
    )
    total_intruders = lora.get("total_intruder_dimensions")
    if total_intruders is None:
        lines.append(_row("intruder dimensions", "not computed (base weights unavailable)"))
        return
    worst = lora.get("max_intruder_module")
    worst_note = (
        f"  ·  worst {worst.get('module')} ({worst.get('intruder_dimensions')})"
        if isinstance(worst, Mapping)
        else ""
    )
    lines.append(
        _row(
            "intruder dimensions",
            (
                f"total {total_intruders} (mean "
                f"{_fmt_num(lora.get('mean_intruder_dimensions'), '.2f')}/module){worst_note}"
            ),
        )
    )
    if lora.get("high_forgetting_risk"):
        reason = (
            lora.get("forgetting_risk_reason")
            or "high intruder-dimension count indicates elevated forgetting risk"
        )
        lines.append(f"  ! HIGH FORGETTING RISK: {reason}")


def format_diff_summary(report_dict: Mapping[str, Any]) -> str:
    """Render a concise plain-English terminal summary of an ``actuator.diff/v1`` report."""
    lines: list[str] = [
        "=" * _WIDTH,
        "  Actuator — model diff",
        "=" * _WIDTH,
        _row("artifact", report_dict.get("artifact", "unknown")),
        _row("against (base)", report_dict.get("base", "unknown")),
        _row("mode", report_dict.get("mode", "unknown")),
    ]
    if report_dict.get("data_source") is not None:
        n_ex = report_dict.get("n_examples")
        suffix = f" ({n_ex} examples)" if isinstance(n_ex, int) else ""
        lines.append(_row("data", f"{report_dict['data_source']}{suffix}"))
    if isinstance(report_dict.get("elapsed_seconds"), (int, float)):
        lines.append(_row("elapsed", f"{float(report_dict['elapsed_seconds']):.2f}s"))
    warnings = list(report_dict.get("warnings") or ())
    if warnings:
        lines.append("\n  WARNINGS")
        lines.extend(f"  ! {warn}" for warn in warnings)

    tokens = report_dict.get("tokens")
    if isinstance(tokens, Mapping):
        _append_tokens_section(lines, tokens)

    layers = report_dict.get("layers")
    if isinstance(layers, Mapping):
        lines.append("\n  LAYER ACTIVATION DRIFT")
        if layers.get("available") is False:
            lines.append(_row("status", f"unavailable ({layers.get('reason', 'unknown')})"))
        else:
            lines.append(
                _row(
                    "layers scanned",
                    f"{layers.get('n_layers', 0)}  ·  mean rel L2 {_fmt_num(layers.get('mean_relative_l2_shift'))}  ·  "
                    f"min cos {_fmt_num(layers.get('min_cosine_similarity'))}",
                )
            )
            top_layers = list(layers.get("most_drifted_layers") or ())
            if top_layers:
                summary_items = [
                    f"layer {item['layer_index']} (rel L2={_fmt_num(item.get('relative_l2_shift'), '.3f')}, "
                    f"cos={_fmt_num(item.get('mean_cosine_similarity'), '.4f')})"
                    for item in top_layers[:5]
                ]
                lines.append(_row("most drifted", "; ".join(summary_items)))

    lora = report_dict.get("lora_spectrum")
    if isinstance(lora, Mapping):
        _append_lora_section(lines, lora)
    elif "lora_spectrum" in report_dict:
        lines.extend(
            [
                "\n  LORA SPECTRAL & INTRUDER-DIMENSION PROFILE",
                _row("status", "not applicable (no LoRA adapter directory)"),
            ]
        )

    concepts = report_dict.get("concepts")
    if isinstance(concepts, Mapping):
        lines.append("\n  CONCEPT PROJECTION SHIFTS")
        if concepts.get("available") is False:
            lines.append(_row("status", f"unavailable ({concepts.get('reason', 'unknown')})"))
        else:
            axes = list(concepts.get("axes") or ())
            if not axes:
                lines.append(_row("axes", "none evaluated"))
            for axis in axes:
                ci = axis.get("bootstrap_ci")
                ci_str = (
                    f"95% CI [{float(ci[0]):+.4f}, {float(ci[1]):+.4f}]"
                    if isinstance(ci, (list, tuple)) and len(ci) == 2 and ci[0] is not None
                    else "95% CI n/a"
                )
                layer_tag = (
                    f" (layer {axis['layer_index']})" if axis.get("layer_index") is not None else ""
                )
                marker = " *" if axis.get("significant") else ""
                lines.append(
                    _row(
                        f"{axis.get('name', 'unknown')}{layer_tag}",
                        f"delta {_fmt_num(axis.get('delta_proj'), '+.4f')}  {ci_str}  "
                        f"[{axis.get('direction', 'unchanged')}{marker}]",
                    )
                )

    lines.append("=" * _WIDTH)
    return "\n".join(lines)

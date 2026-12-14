"""``actuator merge`` — merge checkpoints via mergekit YAML, or compose LoRA adapters.

Supports three mutually exclusive modes:

- ``actuator merge CONFIG.yml --out DIR [--data FILE]`` — runs the user's
  mergekit YAML unchanged (:func:`actuator.doors.mergekit.merge`) into
  ``DIR/model`` and judges the result against each input
  (:func:`actuator.doors.judge`).
- ``actuator merge --lora-soup ADAPTER ... --out DIR [--weights ...] [--method {cat,svd}] [--svd-rank R]``
  — weight-free LoRA adapter combination via exact rank concatenation (``cat``)
  or QR-reduced truncated SVD (``svd``), delegating lazily to
  :func:`actuator.doors.adapters.compose_lora_soup`. PEFT ``linear`` averaging
  is refused.
- ``actuator merge --super-adapter ADAPTER ... --out DIR [--weight 0.5]`` —
  multi-harness orthogonal rank concatenation with pairwise ``Delta W`` cosine
  reporting, delegating lazily to
  :func:`actuator.doors.adapters.compose_super_adapter`.

``COMMAND``/``HELP``/``add_arguments``/``run`` match ``actuator/cli/_main.py``.
Zero ``torch``, ``peft``, or ``mergekit`` imports occur at module load time.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = ["COMMAND", "HELP", "PACK", "add_arguments", "run"]

COMMAND = "merge"
HELP = (
    "merge models via mergekit YAML (with paired verdict) or compose LoRA adapters "
    "(--lora-soup / --super-adapter)"
)

PACK = "format-invariants"
"""The judgement without ``--data``: the shipped probe pack that checks a model still answers
in the format each prompt asks for (``actuator/probes/packs/format-invariants``), which needs no
rows of the user's and no download, and is what a broken merge fails first."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        metavar="CONFIG.yml",
        help=(
            "a mergekit configuration YAML (used unchanged); mutually exclusive with "
            "--lora-soup and --super-adapter"
        ),
    )
    adapter_mode = parser.add_mutually_exclusive_group()
    adapter_mode.add_argument(
        "--lora-soup",
        nargs="+",
        default=None,
        metavar="ADAPTER",
        help=(
            "compose two or more PEFT LoRA adapter directories without base weights "
            "(exact rank concatenation or truncated SVD)"
        ),
    )
    adapter_mode.add_argument(
        "--super-adapter",
        nargs="+",
        default=None,
        metavar="ADAPTER",
        help=(
            "compose multi-harness PEFT LoRA adapters via orthogonal rank concatenation "
            "with pairwise cosine reporting"
        ),
    )
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=None,
        metavar="FLOAT",
        help="with --lora-soup: one scalar weight per adapter (default: equal weights)",
    )
    parser.add_argument(
        "--method",
        default=None,
        metavar="{cat,svd}",
        help=(
            "with --lora-soup: adapter combination method — cat (exact rank concatenation, "
            "default) or svd (QR-reduced truncated SVD); linear is refused"
        ),
    )
    parser.add_argument(
        "--svd-rank",
        type=int,
        default=None,
        metavar="RANK",
        help="with --lora-soup --method svd: target rank for truncated SVD",
    )
    parser.add_argument(
        "--weight",
        type=float,
        default=None,
        metavar="FLOAT",
        help="with --super-adapter: uniform scalar weight per adapter (default: 0.5)",
    )
    parser.add_argument(
        "--acl-scope",
        default=None,
        metavar="SCOPE",
        help=(
            "with --lora-soup or --super-adapter: target ACL scope bound "
            "(public, org, tenant:<id>, or group:<id>)"
        ),
    )
    parser.add_argument(
        "--max-lora-rank",
        type=int,
        default=None,
        metavar="RANK",
        help="with --lora-soup or --super-adapter: maximum allowed effective LoRA rank",
    )
    parser.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help=(
            "a new or empty directory: for mergekit YAML, DIR/model and DIR/against-*; "
            "for adapter composition, the composed PEFT adapter and adapter_composition.json"
        ),
    )
    parser.add_argument(
        "--data",
        metavar="FILE",
        help=(
            f"with CONFIG.yml: your own rows — the merged model and each input answer them; one "
            f"that does worse on them is reported as not certified and, under --strict-gate, "
            f"exits 2 (default: the {PACK} probe pack)"
        ),
    )
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help=(
            "exit 2 when the merged model did worse on --data or on the probe pack (by default "
            "that is reported and the exit code is 0)"
        ),
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="with --lora-soup or --super-adapter: print the composition summary as JSON",
    )


def _print_composition_report(manifest: Mapping[str, Any], *, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(dict(manifest), indent=2, sort_keys=True))
        return
    mode = str(manifest.get("mode", ""))
    method = str(manifest.get("method", ""))
    out_dir = str(manifest.get("out_dir", ""))
    base_model = str(manifest.get("base_model", ""))
    rank = manifest.get("effective_rank")
    acl_scope = str(manifest.get("acl_scope", "org"))
    weights = manifest.get("weights") or []
    weight_text = ", ".join(f"{float(w):g}" for w in weights)
    print(f"  composed {mode} ({method}) into {out_dir}")
    print(f"    base model:     {base_model}")
    print(f"    effective rank: {rank}  (lora_alpha={manifest.get('lora_alpha')})")
    print(f"    weights:        [{weight_text}]")
    print(f"    acl scope:      {acl_scope}")
    cosines = manifest.get("pairwise_cosine") or {}
    if cosines:
        pairs_text = ", ".join(f"{pair}={float(val):+.4f}" for pair, val in sorted(cosines.items()))
        print(
            f"    pairwise cos:   max|cos|={float(manifest.get('max_abs_cosine', 0.0)):.4f}  "
            f"({pairs_text})"
        )
    for warning in manifest.get("warnings") or ():
        print(f"  warning: {warning}")
    print(f"  summary: {Path(out_dir) / 'adapter_composition.json'}")
    print(f"  next: actuator eval {out_dir} --against {base_model} --eval {PACK} --out <dir>")


def run(args: argparse.Namespace) -> int:
    from actuator.doors import data_file, judge, new_out

    config_raw = getattr(args, "config", None)
    lora_soup = getattr(args, "lora_soup", None)
    super_adapter = getattr(args, "super_adapter", None)
    raw_weights = getattr(args, "weights", None)
    raw_method = getattr(args, "method", None)
    svd_rank = getattr(args, "svd_rank", None)
    raw_weight = getattr(args, "weight", None)
    acl_scope = getattr(args, "acl_scope", None)
    max_lora_rank = getattr(args, "max_lora_rank", None)
    out_raw = getattr(args, "out", None)
    data_raw = getattr(args, "data", None)
    as_json = bool(getattr(args, "as_json", False))

    selected_modes = [
        name
        for name, active in (
            ("CONFIG.yml", bool(config_raw)),
            ("--lora-soup", bool(lora_soup)),
            ("--super-adapter", bool(super_adapter)),
        )
        if active
    ]
    if not selected_modes:
        raise ActuatorRefusal(
            "Give either a mergekit CONFIG.yml, --lora-soup ADAPTER ..., or "
            "--super-adapter ADAPTER ... together with --out DIR. Nothing was merged."
        )
    if len(selected_modes) > 1:
        raise ActuatorRefusal(
            f"Cannot combine {' and '.join(selected_modes)}: choose one merge mode. "
            "Nothing was merged."
        )
    if not out_raw:
        raise ActuatorRefusal("--out DIR is required. Nothing was merged.")

    if lora_soup:
        disallowed = [
            flag
            for flag, present in (
                ("--weight", raw_weight is not None),
                ("--data", data_raw is not None),
            )
            if present
        ]
        if disallowed:
            raise ActuatorRefusal(
                f"{', '.join(disallowed)} cannot be combined with --lora-soup "
                "(use --weights for per-adapter weights). Nothing was merged."
            )
        method = (raw_method or "cat").strip().lower()
        if method == "linear":
            raise ActuatorRefusal(
                "PEFT linear LoRA combination is refused because averaging A and B separately "
                "introduces B_i @ A_j cross-terms; use --method cat or --method svd. "
                "Nothing was merged."
            )
        if method not in ("cat", "svd"):
            raise ActuatorRefusal(
                f"Unsupported --method {method!r}; expected 'cat' or 'svd'. Nothing was merged."
            )
        if svd_rank is not None and method != "svd":
            raise ActuatorRefusal(
                "--svd-rank goes with --method svd. Drop --svd-rank or pass --method svd. "
                "Nothing was merged."
            )
        weights = (
            [float(w) for w in raw_weights]
            if raw_weights is not None
            else [1.0 / len(lora_soup)] * len(lora_soup)
        )
        out = new_out(str(out_raw))

        from actuator.doors.adapters import compose_lora_soup

        manifest = compose_lora_soup(
            lora_soup,
            weights=weights,
            out_dir=out,
            method=method,
            svd_rank=svd_rank,
            target_acl_scope=acl_scope,
            max_lora_rank=max_lora_rank,
        )
        _print_composition_report(manifest, as_json=as_json)
        return 0

    if super_adapter:
        disallowed = [
            flag
            for flag, present in (
                ("--weights", raw_weights is not None),
                ("--method", raw_method is not None),
                ("--svd-rank", svd_rank is not None),
                ("--data", data_raw is not None),
            )
            if present
        ]
        if disallowed:
            raise ActuatorRefusal(
                f"{', '.join(disallowed)} cannot be combined with --super-adapter "
                "(use --weight for the uniform adapter weight). Nothing was merged."
            )
        weight = 0.5 if raw_weight is None else float(raw_weight)
        out = new_out(str(out_raw))

        from actuator.doors.adapters import compose_super_adapter

        manifest = compose_super_adapter(
            super_adapter,
            weight=weight,
            out_dir=out,
            target_acl_scope=acl_scope,
            max_lora_rank=max_lora_rank,
        )
        _print_composition_report(manifest, as_json=as_json)
        return 0

    adapter_only_flags = [
        flag
        for flag, present in (
            ("--weights", raw_weights is not None),
            ("--method", raw_method is not None),
            ("--svd-rank", svd_rank is not None),
            ("--weight", raw_weight is not None),
            ("--acl-scope", acl_scope is not None),
            ("--max-lora-rank", max_lora_rank is not None),
        )
        if present
    ]
    if adapter_only_flags:
        raise ActuatorRefusal(
            f"{', '.join(adapter_only_flags)} apply to --lora-soup or --super-adapter, "
            "not mergekit CONFIG.yml runs. Nothing was merged."
        )

    from actuator.doors.mergekit import merge
    from actuator.eval.spec import HELDOUT

    config = Path(str(config_raw))
    if not config.is_file():
        raise ActuatorRefusal(
            f"{config}: no such file. Give a mergekit configuration (the YAML mergekit-yaml "
            f"reads). Nothing was merged."
        )
    out = new_out(str(out_raw))
    data = data_file(data_raw)
    model = out / "model"
    inputs = merge(config, model)
    print(f"  merged into {model}")
    return judge(
        model,
        inputs,
        out,
        evals=[HELDOUT] if data else [PACK],
        data=data,
        strict_gate=bool(getattr(args, "strict_gate", False)),
    )

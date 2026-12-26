"""``actuator merge`` — merge checkpoints via mergekit YAML or compose LoRA adapters."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = ["COMMAND", "HELP", "PACK", "add_arguments", "run"]

COMMAND = "merge"
HELP = "merge models via mergekit YAML or compose LoRA adapters (--lora-soup / --super-adapter)"
PACK = "format-invariants"
_SPECS = (
    ("config", "mergekit YAML config", {"nargs": "?", "metavar": "CONFIG.yml"}),
    ("--weights", "lora-soup weights per adapter", {"type": float, "nargs": "+", "metavar": "F"}),
    ("--method", "lora-soup method: cat or svd", {"metavar": "{cat,svd}"}),
    ("--svd-rank", "lora-soup --method svd rank", {"type": int, "metavar": "RANK"}),
    ("--weight", "super-adapter uniform weight (0.5)", {"type": float, "metavar": "F"}),
    ("--acl-scope", "target ACL scope bound", {"metavar": "SCOPE"}),
    ("--max-lora-rank", "maximum effective LoRA rank", {"type": int, "metavar": "RANK"}),
    ("--out", "new or empty output directory", {"required": True, "metavar": "DIR"}),
    ("--data", "eval rows for paired verdict", {"metavar": "FILE"}),
    ("--strict-gate", "exit 2 on merge regression", {"action": "store_true"}),
    ("--json", "print composition summary JSON", {"dest": "as_json", "action": "store_true"}),
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument(
        "--lora-soup",
        nargs="+",
        metavar="ADAPTER",
        help="compose >=2 LoRA adapters without base weights",
    )
    grp.add_argument(
        "--super-adapter",
        nargs="+",
        metavar="ADAPTER",
        help="compose multi-harness LoRA adapters via orthogonal cat",
    )
    for flag, help_s, kw in _SPECS:
        parser.add_argument(flag, help=help_s, **kw)


def _print_report(m: Mapping[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(dict(m), indent=2, sort_keys=True))
        return
    out = str(m.get("out_dir", ""))
    base = str(m.get("base_model", ""))
    ws = ", ".join(f"{float(w):g}" for w in (m.get("weights") or ()))
    lines = [
        f"  composed {m.get('mode', '')} ({m.get('method', '')}) into {out}",
        f"    base: {base}  |  rank: {m.get('effective_rank')}  |  weights: [{ws}]  "
        f"|  acl: {m.get('acl_scope', 'org')}",
    ]
    cos = m.get("pairwise_cosine")
    if cos:
        pairs = ", ".join(f"{k}={float(v):+.4f}" for k, v in sorted(cos.items()))
        lines.append(
            f"    pairwise cos: max|cos|={float(m.get('max_abs_cosine', 0.0)):.4f} ({pairs})"
        )
    lines.extend(f"  warning: {w}" for w in (m.get("warnings") or ()))
    lines.append(f"  summary: {Path(out) / 'adapter_composition.json'}")
    lines.append(f"  next: actuator eval {out} --against {base} --eval {PACK} --out <dir>")
    print("\n".join(lines))


def run(
    args: argparse.Namespace | Mapping[str, Any],
    out_dir: Path | str | None = None,
    *,
    ctx: Any = None,
) -> int:
    _ = ctx
    from actuator.doors import data_file, judge, new_out

    ns = argparse.Namespace(**dict(args)) if isinstance(args, Mapping) else args
    if out_dir is not None:
        ns.out = str(out_dir)
    vals = vars(ns)
    get = vals.get

    if sum(bool(get(k)) for k in ("config", "lora_soup", "super_adapter")) != 1 or not get("out"):
        raise ActuatorRefusal(
            "Specify exactly one of CONFIG.yml, --lora-soup, or --super-adapter with --out DIR."
        )

    def ban(ks: tuple[str, ...], why: str) -> None:
        bad = [f"--{k.replace('_', '-')}" for k in ks if get(k) is not None]
        if bad:
            raise ActuatorRefusal(f"{', '.join(bad)} {why}.")

    if get("lora_soup") or get("super_adapter"):
        from actuator.doors.adapters import compose

        soup = bool(get("lora_soup"))
        ban(
            ("weight", "data") if soup else ("weights", "method", "svd_rank", "data"),
            f"cannot be combined with --{'lora-soup' if soup else 'super-adapter'}",
        )
        if soup and get("svd_rank") is not None and (get("method") or "").strip().lower() != "svd":
            raise ActuatorRefusal("--svd-rank requires --method svd.")
        man = compose(
            get("lora_soup") or get("super_adapter"),
            out_dir=new_out(str(get("out"))),
            mode="lora_soup" if soup else "super_adapter",
            weights=get("weights") if soup else get("weight"),
            method=get("method"),
            svd_rank=get("svd_rank"),
            target_acl_scope=get("acl_scope"),
            max_lora_rank=get("max_lora_rank"),
        )
        _print_report(man, bool(get("as_json")))
        return 0

    ban(
        ("weights", "method", "svd_rank", "weight", "acl_scope", "max_lora_rank"),
        "apply only to --lora-soup / --super-adapter",
    )
    from actuator.doors.mergekit import merge
    from actuator.eval.spec import HELDOUT

    cfg = Path(str(get("config")))
    if not cfg.is_file():
        raise ActuatorRefusal(f"{cfg}: no such file.")
    out = new_out(str(get("out")))
    data = data_file(get("data"))
    model = out / "model"
    inputs = merge(cfg, model)
    print(f"  merged into {model}")
    return judge(
        model,
        inputs,
        out,
        evals=[HELDOUT] if data else [PACK],
        data=data,
        strict_gate=bool(get("strict_gate")),
    )

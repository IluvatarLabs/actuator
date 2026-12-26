"""Kernel proposals (built-in seeds, an LLM, schedule mutations) and bounded knob autotuning."""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.io.atomic import atomic_write_json

if TYPE_CHECKING:
    from actuator.kernels.verifier import VerificationReceipt

_LOG = logging.getLogger(__name__)
_PROPOSER_PROMPT = (
    "Write an optimized Python/Triton or MLX kernel inside one ```python fence defining "
    "`REPLACED_COUNT = 1` and `run_kernel`."
)
_WARP_LADDER = ((4, 1), (8, 2), (16, 3))
_BLOCK_LADDER = ((1024, 4), (2048, 8), (4096, 8))
_SCHEDULE_TURNS = {
    "num_warps": (4, 8, 16, 2),
    "num_stages": (2, 3, 1, 4),
    "block_size": (1024, 2048, 512, 4096),
}
KNOBS: dict[str, tuple[int, ...]] = {
    "BLOCK_M": (16, 32, 64, 128, 256),
    "BLOCK_N": (16, 32, 64, 128, 256),
    "BLOCK_K": (16, 32, 64, 128),
    "num_warps": (2, 4, 8, 16),
    "num_stages": (1, 2, 3, 4, 5),
    "prefetch_depth": (0, 1, 2, 3),
}


def knob_errors(
    knobs: Mapping[str, Any] | None, allowed: Mapping[str, Sequence[int]] | None
) -> list[str]:
    if knobs and allowed is None:
        return [f"unknown knob(s) provided with empty allowlist: {sorted(knobs)}"]
    errors = []
    for name, value in sorted((knobs or {}).items()):
        if name not in allowed:
            errors.append(f"unknown knob {name!r}")
        elif type(value) is not int or value not in allowed[name]:
            errors.append(f"knob {name!r}={value!r} not in {allowed[name]!r}")
    return errors


def _knob_space(source: str) -> dict[str, tuple[int, ...]]:
    """Knobs ``run_kernel`` accepts: warps and stages for ``**kwargs``, else its named knobs."""
    try:
        body = ast.parse(source).body
    except SyntaxError:
        return {}
    fn = next((n for n in body if isinstance(n, ast.FunctionDef) and n.name == "run_kernel"), None)
    if fn is None:
        return {}
    if fn.args.kwarg is not None:
        return {"num_stages": (1, 2), "num_warps": (4, 8)}
    named = {a.arg for a in (*fn.args.args, *fn.args.kwonlyargs)}
    return {name: values[:2] for name, values in sorted(KNOBS.items()) if name in named}


def verified_us(rec: VerificationReceipt) -> float | None:
    ok = rec.status == "PASS" and rec.timing is not None and rec.timing.valid
    return rec.timing.candidate_us if ok else None


def autotune(
    key: Mapping[str, str],
    source: str,
    evaluate: Callable[[dict[str, Any]], VerificationReceipt],
    *,
    cache_dir: Path,
    max_seconds: float = 60.0,
    max_configs: int = 64,
) -> dict[str, Any]:
    """Time every knob setting ``source`` accepts within ``max_seconds``; cached per ``key``."""
    text = json.dumps(key, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(text.encode()).hexdigest()
    result: dict[str, Any] = {
        "cache_key": {**key, "digest": digest},
        "best_knobs": None,
        "best_latency_us": None,
        "cache_hit": False,
        "trials_evaluated": 0,
        "trials_passed": 0,
        "elapsed_s": 0.0,
        "budget_exhausted": False,
    }
    cache = cache_dir / f"autotune_{digest[:24]}.json"
    if cache.is_file():
        try:
            doc = json.loads(cache.read_text(encoding="utf-8"))
            if doc["cache_key"]["digest"] == digest:
                best = {k: doc[k] for k in ("best_knobs", "best_latency_us")}
                return {**result, **best, "cache_hit": True, "trials_passed": 1}
        except (OSError, KeyError, TypeError, ValueError):
            _LOG.warning("ignoring unreadable autotune cache %s", cache)
    began = time.monotonic()
    space = _knob_space(source)
    for values in itertools.islice(itertools.product(*space.values()), max_configs):
        if time.monotonic() - began >= max_seconds:
            result["budget_exhausted"] = True
            break
        knobs = dict(zip(space, values, strict=True))
        result["trials_evaluated"] += 1
        us = verified_us(evaluate(knobs))
        if us is not None:
            result["trials_passed"] += 1
            if result["best_latency_us"] is None or us < result["best_latency_us"]:
                result.update(best_knobs=knobs, best_latency_us=us)
    if result["best_knobs"] is not None:
        cached = {k: result[k] for k in ("cache_key", "best_knobs", "best_latency_us")}
        atomic_write_json(cache, {**cached, "saved_at": datetime.now(UTC).isoformat()}, indent=2)
    return {**result, "elapsed_s": round(time.monotonic() - began, 4)}


def kernel_source(backend: str, key: str, **constants: Any) -> str:
    """One marked kernel from the backend's kernel module as standalone ``run_kernel`` source."""
    module = "_mlx_kernels.py" if backend == "mlx_metal" else "_triton_kernels.py"
    text = Path(__file__).resolve().with_name(module).read_text(encoding="utf-8")
    header, *sections = re.split(r"^# kernel: ", text, flags=re.MULTILINE)
    kernels = dict(section.split("\n", 1) for section in sections)
    if key not in kernels:
        known = sorted({name.split(":")[0] for name in kernels})
        raise ValueError(f"Unsupported op_family {key!r}; expected one of {known}")
    header = header.split('"""', 2)[2].strip()
    for name, value in constants.items():
        header = re.sub(rf"^{name} = .*$", f"{name} = {value!r}", header, flags=re.MULTILINE)
    body = kernels[key].replace(f"def {key.replace(':', '_')}(", "def run_kernel(").strip()
    return f"{header}\n\nREPLACED_COUNT = 1\n\n\n{body}\n"


def _builtin_seeds(op_family: str, backend: str) -> list[str]:
    if backend == "mlx_metal":
        fused = op_family in ("rmsnorm", "layernorm")
        return [kernel_source(backend, f"{op_family}:fast")] if fused else []
    if op_family in ("silu_mul", "gelu_tanh", "scale_add"):
        ladder = [{"BLOCK_SIZE": size, "NUM_WARPS": warps} for size, warps in _BLOCK_LADDER]
    elif op_family in ("rmsnorm", "layernorm", "softmax"):
        ladder = [{"NUM_WARPS": warps, "NUM_STAGES": stages} for warps, stages in _WARP_LADDER]
    else:
        return []
    if op_family == "rmsnorm":
        for i, evict in enumerate(("", "", "evict_first")):
            ladder[i] |= {"ROWS": 1 << i, "EVICT": evict}
    variants = [kernel_source(backend, op_family, **constants) for constants in ladder]
    if op_family == "rmsnorm":
        variants.append(kernel_source(backend, "rmsnorm:aten"))
    return variants


def _mutate(source: str, idx: int) -> str:
    """Move the schedule constants to the next setting; failing that, tag a distinct variant."""
    mutated = source
    for name, values in _SCHEDULE_TURNS.items():
        setting = rf"\g<1>{values[idx % 4]}"
        mutated = re.sub(rf"\b({name}\s*=\s*)\d+", setting, mutated, flags=re.IGNORECASE)
    if mutated != source:
        return mutated
    return (
        f"_ACTUATOR_VARIANT = {idx + 1}\n{source.rstrip()}\n_ACTUATOR_ORIG_RUN = run_kernel\n"
        "def run_kernel(*a, **kw):\n    return _ACTUATOR_ORIG_RUN(*a, **kw)\n"
    )


def _ask_model(model: str, prompt: str, idx: int) -> str:
    from actuator.eval.providers import complete_text
    from actuator.probes.envs.base import extract_fenced_block

    try:
        kw = {"temperature": 0.4, "max_tokens": 2048, "emit_notice": False}
        raw = complete_text(model, prompt, system_prompt=_PROPOSER_PROMPT, **kw) or ""
    except Exception as exc:
        _LOG.warning("LLM proposer %s failed on fork %d: %s", model, idx, exc)
        return ""
    fenced = extract_fenced_block(raw, ("python", "py", ""))
    return (fenced or (raw if "def run_kernel" in raw else "")).strip()


def _source_hash(source: str) -> str:
    try:
        source = ast.dump(ast.parse(source))
    except SyntaxError:
        source = source.strip()
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _frontier(board: list[dict[str, Any]], shown: int = 8) -> str:
    """The results so far, as the proposer reads them."""
    if not board:
        return "Run-local board: no measured candidates yet."
    lines = ["Run-local measured evidence board:"]
    passing = [e for e in board if e["speedup"] is not None]
    if passing:
        b = max(passing, key=lambda e: e["speedup"])
        lines.append(
            f"- Best verified: fork={b['fork_id']} speedup={b['speedup']:.3f}x "
            f"latency_us={b['candidate_us']} sha={b['source_sha256'][:12]}"
        )
    lines.extend(
        f"- [{e['status']}] fork={e['fork_id']} err={e['error_class'] or 'none'} "
        f"speedup={e['speedup']} note={e['summary']}"
        for e in board[-shown:]
    )
    return "\n".join(lines)


def _append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, separators=(",", ":")) + "\n")


def synthesize(
    *,
    run_dir: Path,
    spec: Any,
    backend: str,
    seed_source: str,
    seed_is_builtin: bool,
    proposer_model: str | None,
    verify: Callable[[str], VerificationReceipt],
    num_forks: int = 4,
) -> tuple[str | None, VerificationReceipt | None, dict[str, Any]]:
    """Propose and verify ``num_forks`` kernels for one bench task: the fastest that passes, its
    receipt, and a summary. Every attempt goes to ``board.jsonl`` and ``forge_trajectories.jsonl``,
    and the board so far is shown to the proposer before each fork."""
    seeds = _builtin_seeds(spec.op_family, backend)
    pool = [*seeds, seed_source] if seed_is_builtin and seeds else [seed_source, *seeds]
    run_id = run_dir.name or "kernel-opt"
    board_path = run_dir / "board.jsonl"
    trajectories = run_dir / "forge_trajectories.jsonl"
    board: list[dict[str, Any]] = []
    tried: set[str] = set()
    best: tuple[str, VerificationReceipt] | None = None
    best_rank = (0.0, 0.0)
    last_failure: str | None = None
    for idx in range(num_forks):
        prompt = (
            f"Target op family: {spec.op_family}\nFork: {idx}\n"
            f"Spec:\n{spec.reference_torch_code.strip()}\n\n"
            f"{_frontier(board)}\n\nWrite an optimized kernel defining `run_kernel`."
        )
        source = _ask_model(proposer_model, prompt, idx) if proposer_model and idx else ""
        source = source or (pool[idx] if idx < len(pool) else _mutate(pool[idx % len(pool)], idx))
        sha = _source_hash(source)
        row: dict[str, Any] = {
            "fork_id": f"fork-{idx:03d}",
            "op_family": spec.op_family,
            "source_sha256": sha,
            "status": "DUPLICATE",
            "error_class": "duplicate_candidate",
            "speedup": None,
            "candidate_us": None,
            "summary": "dup",
        }
        if sha not in tried:
            tried.add(sha)
            rec = verify(source)
            timing = rec.timing
            passed = verified_us(rec) is not None
            if passed:
                rank = (timing.speedup or 0.0, -timing.candidate_us)
                if best is None or rank > best_rank:
                    best = (source, rec)
                    best_rank = rank
                note = f"verified ({rec.isolation_mode}); speedup={timing.speedup}"
                row.update(status="PASS", error_class="", summary=note)
                row.update(speedup=timing.speedup, candidate_us=timing.candidate_us)
            else:
                last_failure = source
                error = rec.error_class or (timing.reason if timing else "verification_failed")
                row.update(status=rec.status, error_class=error, summary=rec.error_message[:180])
            attempt = {
                "run_id": run_id,
                "op_family": spec.op_family,
                "task_id": spec.task_id,
                "prompt": prompt,
                "passing_kernel": source if passed else (best[0] if best else None),
                "failing_kernel": last_failure,
                "error_class": row["error_class"],
                "speedup": row["speedup"],
                "candidate_us": row["candidate_us"],
                "baseline_us": timing.baseline_us if timing else None,
                "isolation_mode": rec.isolation_mode,
                "verified": passed,
                "merkle_hash": sha,
            }
            _append(trajectories, attempt)
        row["created_at"] = datetime.now(UTC).isoformat()
        board.append(row)
        _append(board_path, row)
    source, receipt = best or (None, None)
    won = receipt.timing if receipt else None
    return (
        source,
        receipt,
        {
            "run_id": run_id,
            "op_family": spec.op_family,
            "forks_run": num_forks,
            "unique_candidates": len(tried),
            "duplicates_skipped": num_forks - len(tried),
            "passing_candidates": sum(not row["error_class"] for row in board),
            "best_speedup": won.speedup if won else None,
            "best_latency_us": won.candidate_us if won else None,
            "board_path": str(board_path),
            "trajectories_path": str(trajectories),
            "best_receipt": receipt.as_dict() if receipt else None,
            "trajectory_count": len(tried),
        },
    )

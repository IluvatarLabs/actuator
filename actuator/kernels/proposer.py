"""Layered GPU kernel proposer: deterministic autotuner, PTX feedback hook, and Fork-and-Flush synthesis.

Pure stdlib at import time; zero top-level ``torch`` imports.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import itertools
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.kernels._templates import (
    build_proposal_generator,
    mutate_kernel_source,
    propose_builtin_variants,
)
from actuator.kernels.verifier import KnobSpec, VerificationReceipt, validate_knobs

__all__ = [
    "DEFAULT_KNOB_SPECS",
    "AutotuneCacheKey",
    "AutotuneResult",
    "BoardEntry",
    "DeterministicKnobAutotuner",
    "EmmyCompileResult",
    "EmmyPtxHook",
    "ForkAndFlushProposer",
    "ForgeTrajectoryRecord",
    "RunLocalBoard",
    "SynthesisReport",
    "build_proposal_generator",
    "merkle_ast_hash",
    "mutate_kernel_source",
    "propose_builtin_variants",
]

DEFAULT_KNOB_SPECS: dict[str, KnobSpec] = {
    "BLOCK_M": KnobSpec(name="BLOCK_M", kind="int", allowed_values=(16, 32, 64, 128, 256)),
    "BLOCK_N": KnobSpec(name="BLOCK_N", kind="int", allowed_values=(16, 32, 64, 128, 256)),
    "BLOCK_K": KnobSpec(name="BLOCK_K", kind="int", allowed_values=(16, 32, 64, 128)),
    "num_warps": KnobSpec(name="num_warps", kind="int", allowed_values=(2, 4, 8, 16)),
    "num_stages": KnobSpec(name="num_stages", kind="int", allowed_values=(1, 2, 3, 4, 5)),
    "prefetch_depth": KnobSpec(name="prefetch_depth", kind="int", allowed_values=(0, 1, 2, 3)),
}


def _strip_comments_and_whitespace(source: str) -> list[str]:
    cleaned = re.sub(r"//[^\n]*|#[^\n]*", " ", re.sub(r"/\*.*?\*/", " ", source, flags=re.DOTALL))
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|[^\sA-Za-z0-9_]", cleaned)


def _merkle_node_hash(node: ast.AST) -> str:
    if isinstance(node, ast.Constant):
        return hashlib.sha256(
            f"CONST:{type(node.value).__name__}:{node.value!r}".encode()
        ).hexdigest()
    parts = [type(node).__name__]
    for fn, val in ast.iter_fields(node):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module))
            and fn == "body"
            and isinstance(val, list)
            and val
            and isinstance(val[0], ast.Expr)
            and isinstance(val[0].value, ast.Constant)
            and isinstance(val[0].value.value, str)
        ):
            val = val[1:]
        if isinstance(val, ast.AST):
            parts.append(f"{fn}={_merkle_node_hash(val)}")
        elif isinstance(val, list):
            parts.append(
                (
                    f"{fn}=["
                    f"{','.join(_merkle_node_hash(x) if isinstance(x, ast.AST) else repr(x) for x in val)}"
                    "]"
                )
            )
        else:
            parts.append(f"{fn}={val!r}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def merkle_ast_hash(source: str) -> str:
    """Compute a deterministic Merkle structural hash for Triton/Python or CUDA/PTX source."""
    text = (source or "").strip()
    if not text:
        return hashlib.sha256(b"").hexdigest()
    try:
        return _merkle_node_hash(ast.parse(text))
    except SyntaxError:
        leaves = [
            hashlib.sha256(tok.encode()).hexdigest() for tok in _strip_comments_and_whitespace(text)
        ]
        if not leaves:
            return hashlib.sha256(b"").hexdigest()
        while len(leaves) > 1:
            leaves = [
                hashlib.sha256(
                    f"{leaves[i]}:{leaves[i + 1] if i + 1 < len(leaves) else leaves[i]}".encode()
                ).hexdigest()
                for i in range(0, len(leaves), 2)
            ]
        return leaves[0]


@dataclass(frozen=True)
class AutotuneCacheKey:
    """Deterministic cache key bound to model, GPU architecture, driver, op, and shape."""

    model_sha: str
    gpu_arch: str
    driver_ver: str
    op_family: str = "generic"
    shape_sig: str = "default"

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def as_dict(self) -> dict[str, str]:
        return {**asdict(self), "digest": self.digest()}


@dataclass(frozen=True)
class AutotuneResult:
    """Best verified knob configuration found within the deterministic budget."""

    cache_key: AutotuneCacheKey
    best_knobs: dict[str, Any] | None
    best_latency_us: float | None
    cache_hit: bool
    trials_evaluated: int
    trials_passed: int
    elapsed_s: float
    budget_exhausted: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key.as_dict(),
            "best_knobs": dict(self.best_knobs) if self.best_knobs else None,
            "best_latency_us": self.best_latency_us,
            "cache_hit": self.cache_hit,
            "trials_evaluated": self.trials_evaluated,
            "trials_passed": self.trials_passed,
            "elapsed_s": round(self.elapsed_s, 4),
            "budget_exhausted": self.budget_exhausted,
        }


class DeterministicKnobAutotuner:
    """Bounded ``<60s`` deterministic knob autotuner with persistent cache."""

    def __init__(
        self,
        *,
        cache_dir: str | Path | None = None,
        knob_specs: Mapping[str, KnobSpec] | None = None,
        max_seconds: float = 60.0,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else None
        self.knob_specs = dict(knob_specs or DEFAULT_KNOB_SPECS)
        self.max_seconds = float(max_seconds)

    def _cache_path(self, key: AutotuneCacheKey) -> Path | None:
        return (
            None
            if self.cache_dir is None
            else self.cache_dir / f"autotune_{key.digest()[:24]}.json"
        )

    def load_cached(self, key: AutotuneCacheKey) -> dict[str, Any] | None:
        path = self._cache_path(key)
        if path is None or not path.is_file():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return (
            doc
            if isinstance(doc, dict) and (doc.get("cache_key") or {}).get("digest") == key.digest()
            else None
        )

    def save_cached(
        self, key: AutotuneCacheKey, best_knobs: Mapping[str, Any], best_us: float
    ) -> None:
        path = self._cache_path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "cache_key": key.as_dict(),
                    "best_knobs": dict(best_knobs),
                    "best_latency_us": float(best_us),
                    "saved_at": datetime.now(UTC).isoformat(),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    def expand_grid(
        self, search_space: Mapping[str, Sequence[Any]], *, max_configs: int = 64
    ) -> list[dict[str, Any]]:
        keys = sorted(search_space.keys())
        configs: list[dict[str, Any]] = []
        for combo in itertools.product(*(list(search_space[k]) for k in keys)):
            cfg = dict(zip(keys, combo, strict=True))
            if validate_knobs(cfg, self.knob_specs)[0]:
                configs.append(cfg)
            if len(configs) >= max_configs:
                break
        return configs

    def tune(
        self,
        *,
        cache_key: AutotuneCacheKey,
        search_space: Mapping[str, Sequence[Any]],
        evaluate_fn: Callable[[Mapping[str, Any]], VerificationReceipt],
        max_configs: int = 64,
        use_cache: bool = True,
    ) -> AutotuneResult:
        if use_cache:
            cached = self.load_cached(cache_key)
            if cached and (isinstance(cached.get("best_knobs"), dict)):
                return AutotuneResult(
                    cache_key,
                    dict(cached["best_knobs"]),
                    float(cached["best_latency_us"]),
                    True,
                    0,
                    1,
                    0.0,
                    False,
                )
        t0 = time.monotonic()
        best_knobs: dict[str, Any] | None = None
        best_us: float | None = None
        evaluated = passed = 0
        exhausted = False
        for cfg in self.expand_grid(search_space, max_configs=max_configs):
            if (time.monotonic() - t0) >= self.max_seconds:
                exhausted = True
                break
            evaluated += 1
            rec = evaluate_fn(cfg)
            if (
                rec.correct
                and rec.status == "PASS"
                and rec.timing
                and rec.timing.valid
                and rec.timing.candidate_us is not None
            ):
                passed += 1
                cu = float(rec.timing.candidate_us)
                if best_us is None or cu < best_us:
                    best_us = cu
                    best_knobs = dict(cfg)
        if best_knobs is not None and best_us is not None and use_cache:
            self.save_cached(cache_key, best_knobs, best_us)
        return AutotuneResult(
            cache_key,
            best_knobs,
            best_us,
            False,
            evaluated,
            passed,
            time.monotonic() - t0,
            exhausted,
        )


@dataclass(frozen=True)
class EmmyCompileResult:
    """Outcome of the optional ``emmy-ml`` PTX compiler stage."""

    available: bool
    skipped: bool
    deduplicated: bool
    merkle_hash: str
    ptx_source: str = ""
    notes: str = ""
    compiled_ok: bool = True
    error_message: str = ""
    ptx_metrics: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["has_ptx"] = bool(d.pop("ptx_source"))
        return d


def _summarize_ptx_metrics(ptx: str) -> dict[str, Any]:
    lines = ptx.splitlines()
    return {
        "ptx_lines": len(lines),
        "reg_decls": sum(1 for ln in lines if ln.lstrip().startswith(".reg ")),
        "local_spills": sum(1 for ln in lines if ".local" in ln),
    }


class EmmyPtxHook:
    """Optional ``emmy-ml`` PTX compiler hook with Merkle structural dedup and error feedback."""

    def __init__(self) -> None:
        self._seen_hashes: set[str] = set()

    @staticmethod
    def is_available() -> bool:
        return (
            importlib.util.find_spec("emmy_ml") is not None
            or importlib.util.find_spec("emmy") is not None
        )

    def compile_or_skip(self, source: str, *, target_sm: str = "sm_90") -> EmmyCompileResult:
        digest = merkle_ast_hash(source)
        if digest in self._seen_hashes:
            return EmmyCompileResult(
                self.is_available(), True, True, digest, notes="skipped duplicate Merkle AST hash"
            )
        self._seen_hashes.add(digest)
        if not self.is_available():
            return EmmyCompileResult(
                False, True, False, digest, notes="emmy-ml not installed; skipped PTX lowering"
            )
        mod_name = "emmy_ml" if importlib.util.find_spec("emmy_ml") is not None else "emmy"
        compile_fn = getattr(__import__(mod_name), "compile_ptx", None)
        if not callable(compile_fn):
            return EmmyCompileResult(
                True, True, False, digest, notes=f"{mod_name} does not expose compile_ptx; skipped"
            )
        try:
            ptx = str(compile_fn(source, target=target_sm))
        except Exception as exc:
            return EmmyCompileResult(
                True,
                False,
                False,
                digest,
                compiled_ok=False,
                error_message=f"{type(exc).__name__}: {exc}",
                notes=f"{mod_name}.compile_ptx failed ({target_sm})",
            )
        metrics = _summarize_ptx_metrics(ptx)
        return EmmyCompileResult(
            True,
            False,
            False,
            digest,
            ptx_source=ptx,
            compiled_ok=True,
            ptx_metrics=metrics,
            notes=(
                f"compiled ({target_sm}); regs={metrics['reg_decls']} spills="
                f"{metrics['local_spills']}"
            ),
        )


@dataclass(frozen=True)
class BoardEntry:
    """One measured run-local evidence item posted to :class:`RunLocalBoard`."""

    fork_id: str
    op_family: str
    merkle_hash: str
    status: str
    error_class: str
    speedup: float | None
    candidate_us: float | None
    summary: str
    created_at: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class RunLocalBoard:
    """Live run-local message board holding only measured evidence from this run."""

    def __init__(self, board_path: str | Path | None = None) -> None:
        self.board_path = Path(board_path).expanduser() if board_path is not None else None
        self.entries: list[BoardEntry] = []

    def post(self, entry: BoardEntry) -> None:
        stamped = BoardEntry(
            entry.fork_id,
            entry.op_family,
            entry.merkle_hash,
            entry.status,
            entry.error_class,
            entry.speedup,
            entry.candidate_us,
            entry.summary,
            entry.created_at or datetime.now(UTC).isoformat(),
        )
        self.entries.append(stamped)
        if self.board_path is not None:
            self.board_path.parent.mkdir(parents=True, exist_ok=True)
            with self.board_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(stamped.as_dict(), separators=(",", ":")) + "\n")

    def render_frontier(self, *, max_entries: int = 8) -> str:
        if not self.entries:
            return "Run-local board: no measured candidates yet."
        passing = sorted(
            (e for e in self.entries if e.status == "PASS" and e.speedup is not None),
            key=lambda e: -(e.speedup or 0.0),
        )
        lines = ["Run-local measured evidence board:"]
        if passing:
            b = passing[0]
            lines.append(
                (
                    f"- Best verified kernel: fork={b.fork_id} speedup={b.speedup:.3f}x "
                    f"latency_us={b.candidate_us} hash={b.merkle_hash[:12]}"
                )
            )
        for item in self.entries[-max_entries:]:
            lines.append(
                (
                    f"- [{item.status}] fork={item.fork_id} err={item.error_class or 'none'} "
                    f"speedup={item.speedup} note={item.summary}"
                )
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class ForgeTrajectoryRecord:
    """Structured kernel synthesis trajectory emitted for ``actuator forge``."""

    run_id: str
    op_family: str
    task_id: str
    prompt: str
    passing_kernel: str | None
    failing_kernel: str | None
    error_class: str
    speedup: float | None
    candidate_us: float | None
    baseline_us: float | None
    isolation_mode: str
    verified: bool
    merkle_hash: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SynthesisReport:
    """Aggregate report from a Fork-and-Flush kernel synthesis campaign."""

    run_id: str
    op_family: str
    forks_run: int
    unique_candidates: int
    duplicates_skipped: int
    passing_candidates: int
    best_source: str | None
    best_speedup: float | None
    best_latency_us: float | None
    best_receipt: VerificationReceipt | None
    board_path: str | None
    trajectories_path: str | None
    trajectories: list[ForgeTrajectoryRecord] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "op_family": self.op_family,
            "forks_run": self.forks_run,
            "unique_candidates": self.unique_candidates,
            "duplicates_skipped": self.duplicates_skipped,
            "passing_candidates": self.passing_candidates,
            "best_speedup": self.best_speedup,
            "best_latency_us": self.best_latency_us,
            "best_receipt": self.best_receipt.as_dict() if self.best_receipt else None,
            "board_path": self.board_path,
            "trajectories_path": self.trajectories_path,
            "trajectory_count": len(self.trajectories),
        }


class ForkAndFlushProposer:
    """Fork-and-Flush kernel synthesizer with PTX feedback pruning, live board, and Forge streaming."""

    def __init__(
        self,
        *,
        run_dir: str | Path,
        run_id: str = "kernel-opt",
        emmy_hook: EmmyPtxHook | None = None,
    ) -> None:
        self.run_dir = Path(run_dir).expanduser()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.board = RunLocalBoard(self.run_dir / "board.jsonl")
        self.trajectories_path = self.run_dir / "forge_trajectories.jsonl"
        self.emmy_hook = emmy_hook or EmmyPtxHook()
        self._seen_hashes: set[str] = set()

    def build_fork_prompt(self, *, op_family: str, op_spec: str, fork_index: int) -> str:
        return (
            f"Target op family: {op_family}\nFork index: {fork_index}\nSpecification:\n{op_spec.strip()}\n\n"
            f"{self.board.render_frontier()}\n\nWrite a standalone optimized GPU kernel defining `run_kernel`."
        )

    def _append_trajectory(self, record: ForgeTrajectoryRecord) -> None:
        with self.trajectories_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.as_dict(), separators=(",", ":")) + "\n")

    def run(
        self,
        *,
        op_family: str,
        task_id: str,
        op_spec: str,
        generator_fn: Callable[[str, int], str],
        verify_fn: Callable[[str], VerificationReceipt],
        num_forks: int = 4,
    ) -> SynthesisReport:
        best_source = last_fail = None
        best_speedup = best_us = None
        best_receipt: VerificationReceipt | None = None
        unique = dups = passing = 0
        trajs: list[ForgeTrajectoryRecord] = []

        for idx in range(max(1, int(num_forks))):
            fid = f"fork-{idx:03d}"
            prompt = self.build_fork_prompt(op_family=op_family, op_spec=op_spec, fork_index=idx)
            src = str(generator_fn(prompt, idx) or "")
            mh = merkle_ast_hash(src)
            if not src.strip() or mh in self._seen_hashes:
                dups += 1
                self.board.post(
                    BoardEntry(
                        fid,
                        op_family,
                        mh,
                        "DUPLICATE",
                        "duplicate_candidate",
                        None,
                        None,
                        "deduplicated via Merkle AST hash",
                    )
                )
                continue
            self._seen_hashes.add(mh)
            unique += 1

            ptx_res = self.emmy_hook.compile_or_skip(src)
            if ptx_res.deduplicated:
                dups += 1
                self.board.post(
                    BoardEntry(
                        fid,
                        op_family,
                        mh,
                        "DUPLICATE",
                        "duplicate_candidate",
                        None,
                        None,
                        "deduplicated by EmmyPtxHook",
                    )
                )
                continue
            if not ptx_res.skipped and not ptx_res.compiled_ok:
                last_fail = src
                self.board.post(
                    BoardEntry(
                        fid,
                        op_family,
                        mh,
                        "PTX_FAIL",
                        "ptx_compile_error",
                        None,
                        None,
                        f"pruned by EmmyPtxHook: {(ptx_res.error_message or ptx_res.notes)[:180]}",
                    )
                )
                rec = ForgeTrajectoryRecord(
                    self.run_id,
                    op_family,
                    task_id,
                    prompt,
                    best_source,
                    src,
                    "ptx_compile_error",
                    None,
                    None,
                    None,
                    "emmy_ptx",
                    False,
                    mh,
                )
                trajs.append(rec)
                self._append_trajectory(rec)
                continue

            ptx_note = f"; {ptx_res.notes}" if (not ptx_res.skipped and ptx_res.ptx_metrics) else ""
            receipt = verify_fn(src)
            tm = receipt.timing
            sp = tm.speedup if (tm and tm.valid) else None
            cu = tm.candidate_us if (tm and tm.valid) else None
            bu = tm.baseline_us if tm else None
            if receipt.correct and receipt.status == "PASS" and tm and tm.valid:
                passing += 1
                self.board.post(
                    BoardEntry(
                        fid,
                        op_family,
                        mh,
                        "PASS",
                        "",
                        sp,
                        cu,
                        f"verified ({receipt.isolation_mode}); speedup={sp}{ptx_note}",
                    )
                )
                is_better = (
                    best_receipt is None
                    or (sp is not None and (best_speedup is None or sp > best_speedup))
                    or (
                        sp is None
                        and best_speedup is None
                        and cu is not None
                        and (best_us is None or cu < best_us)
                    )
                )
                if is_better:
                    best_source = src
                    best_speedup = sp
                    best_us = cu
                    best_receipt = receipt
                rec = ForgeTrajectoryRecord(
                    self.run_id,
                    op_family,
                    task_id,
                    prompt,
                    src,
                    last_fail,
                    "",
                    sp,
                    cu,
                    bu,
                    receipt.isolation_mode,
                    True,
                    mh,
                )
            else:
                last_fail = src
                ec = receipt.error_class or (tm.reason if tm else "verification_failed")
                self.board.post(
                    BoardEntry(
                        fid,
                        op_family,
                        mh,
                        receipt.status,
                        ec,
                        None,
                        None,
                        f"{receipt.error_message[:180]}{ptx_note}",
                    )
                )
                rec = ForgeTrajectoryRecord(
                    self.run_id,
                    op_family,
                    task_id,
                    prompt,
                    best_source,
                    src,
                    ec,
                    None,
                    None,
                    bu,
                    receipt.isolation_mode,
                    False,
                    mh,
                )
            trajs.append(rec)
            self._append_trajectory(rec)

        return SynthesisReport(
            self.run_id,
            op_family,
            max(1, int(num_forks)),
            unique,
            dups,
            passing,
            best_source,
            best_speedup,
            best_us,
            best_receipt,
            str(self.board.board_path) if self.board.board_path else None,
            str(self.trajectories_path),
            trajs,
        )

"""Layered GPU kernel proposer: deterministic autotuner, PTX hook, and Fork-and-Flush synthesis.

Three composable stages:
1. **Deterministic on-device knob autotuner (<60s):** bounded search over
   ``BLOCK_M``, ``BLOCK_N``, ``BLOCK_K``, ``num_warps``, ``num_stages``, and
   ``prefetch_depth`` cached deterministically by
   ``(model_sha, gpu_arch, driver_ver, op_family, shape_sig)``.
2. **Optional ``emmy-ml`` PTX compiler hook + Merkle-hash AST dedup:** skips
   cleanly when ``emmy-ml`` is not installed; deduplicates structurally
   identical Triton/CUDA candidates via bottom-up AST/token Merkle hashing
   before burning GPU seconds.
3. **Fork-and-Flush LLM/agent synthesis:** generates candidates from fresh
   context forks seeded exclusively with the op specification and a live
   run-local evidence board (no static pre-authored playbooks), streaming
   structured JSONL trajectories ``(prompt, passing_kernel, failing_kernel,
   error_class, speedup)`` ready for ``actuator forge``.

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
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    "merkle_ast_hash",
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
    no_block = re.sub(r"/\*.*?\*/", " ", source, flags=re.DOTALL)
    no_line = re.sub(r"//[^\n]*|#[^\n]*", " ", no_block)
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|[^\sA-Za-z0-9_]", no_line)


def _merkle_node_hash(node: ast.AST) -> str:
    """Compute a structural Merkle SHA-256 hash for a Python AST subtree.

    Ignores comments, formatting, line numbers, and standalone string docstrings
    while preserving exact control flow, operators, constants, and structure.
    """
    if isinstance(node, ast.Constant):
        payload = f"CONST:{type(node.value).__name__}:{node.value!r}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    parts: list[str] = [type(node).__name__]
    for field_name, value in ast.iter_fields(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if field_name == "body" and isinstance(value, list) and value:
                first = value[0]
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    value = value[1:]
        if isinstance(value, ast.AST):
            parts.append(f"{field_name}={_merkle_node_hash(value)}")
        elif isinstance(value, list):
            child_hashes = [
                _merkle_node_hash(item) if isinstance(item, ast.AST) else repr(item)
                for item in value
            ]
            parts.append(f"{field_name}=[{','.join(child_hashes)}]")
        else:
            parts.append(f"{field_name}={value!r}")

    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def merkle_ast_hash(source: str) -> str:
    """Compute a deterministic Merkle structural hash for Triton/Python or CUDA/PTX source."""
    text = (source or "").strip()
    if not text:
        return hashlib.sha256(b"").hexdigest()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tokens = _strip_comments_and_whitespace(text)
        # Pairwise Merkle folding over normalized non-Python tokens (CUDA C++ / PTX).
        leaves = [hashlib.sha256(tok.encode("utf-8")).hexdigest() for tok in tokens]
        if not leaves:
            return hashlib.sha256(b"").hexdigest()
        level = leaves
        while len(level) > 1:
            nxt: list[str] = []
            for idx in range(0, len(level), 2):
                left = level[idx]
                right = level[idx + 1] if idx + 1 < len(level) else left
                nxt.append(hashlib.sha256(f"{left}:{right}".encode("utf-8")).hexdigest())
            level = nxt
        return level[0]
    return _merkle_node_hash(tree)


@dataclass(frozen=True)
class AutotuneCacheKey:
    """Deterministic cache key bound to model, GPU architecture, driver, op, and shape."""

    model_sha: str
    gpu_arch: str
    driver_ver: str
    op_family: str = "generic"
    shape_sig: str = "default"

    def digest(self) -> str:
        payload = json.dumps(
            {
                "model_sha": self.model_sha,
                "gpu_arch": self.gpu_arch,
                "driver_ver": self.driver_ver,
                "op_family": self.op_family,
                "shape_sig": self.shape_sig,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def as_dict(self) -> dict[str, str]:
        return {
            "model_sha": self.model_sha,
            "gpu_arch": self.gpu_arch,
            "driver_ver": self.driver_ver,
            "op_family": self.op_family,
            "shape_sig": self.shape_sig,
            "digest": self.digest(),
        }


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
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"autotune_{key.digest()[:24]}.json"

    def load_cached(self, key: AutotuneCacheKey) -> dict[str, Any] | None:
        path = self._cache_path(key)
        if path is None or not path.is_file():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(doc, dict):
            return None
        if (doc.get("cache_key") or {}).get("digest") != key.digest():
            return None
        return doc

    def save_cached(self, key: AutotuneCacheKey, best_knobs: Mapping[str, Any], best_us: float) -> None:
        path = self._cache_path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cache_key": key.as_dict(),
            "best_knobs": dict(best_knobs),
            "best_latency_us": float(best_us),
            "saved_at": datetime.now(UTC).isoformat(),
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def expand_grid(
        self,
        search_space: Mapping[str, Sequence[Any]],
        *,
        max_configs: int = 64,
    ) -> list[dict[str, Any]]:
        """Deterministically expand a knob grid and validate every config against ``knob_specs``."""
        keys = sorted(search_space.keys())
        value_lists = [list(search_space[k]) for k in keys]
        configs: list[dict[str, Any]] = []
        for combo in itertools.product(*value_lists):
            cfg = dict(zip(keys, combo, strict=True))
            ok, _errs = validate_knobs(cfg, self.knob_specs)
            if ok:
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
        """Run bounded deterministic knob search, caching verified winners."""
        if use_cache:
            cached = self.load_cached(cache_key)
            if cached is not None and isinstance(cached.get("best_knobs"), dict):
                return AutotuneResult(
                    cache_key=cache_key,
                    best_knobs=dict(cached["best_knobs"]),
                    best_latency_us=float(cached["best_latency_us"]),
                    cache_hit=True,
                    trials_evaluated=0,
                    trials_passed=1,
                    elapsed_s=0.0,
                    budget_exhausted=False,
                )

        t_start = time.monotonic()
        configs = self.expand_grid(search_space, max_configs=max_configs)
        best_knobs: dict[str, Any] | None = None
        best_us: float | None = None
        evaluated = 0
        passed = 0
        budget_exhausted = False

        for cfg in configs:
            if (time.monotonic() - t_start) >= self.max_seconds:
                budget_exhausted = True
                break
            evaluated += 1
            receipt = evaluate_fn(cfg)
            if (
                receipt.correct
                and receipt.status == "PASS"
                and receipt.timing is not None
                and receipt.timing.valid
                and receipt.timing.candidate_us is not None
            ):
                passed += 1
                cand_us = float(receipt.timing.candidate_us)
                if best_us is None or cand_us < best_us:
                    best_us = cand_us
                    best_knobs = dict(cfg)

        elapsed = time.monotonic() - t_start
        if best_knobs is not None and best_us is not None and use_cache:
            self.save_cached(cache_key, best_knobs, best_us)

        return AutotuneResult(
            cache_key=cache_key,
            best_knobs=best_knobs,
            best_latency_us=best_us,
            cache_hit=False,
            trials_evaluated=evaluated,
            trials_passed=passed,
            elapsed_s=elapsed,
            budget_exhausted=budget_exhausted,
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

    def as_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "skipped": self.skipped,
            "deduplicated": self.deduplicated,
            "merkle_hash": self.merkle_hash,
            "has_ptx": bool(self.ptx_source),
            "notes": self.notes,
        }


class EmmyPtxHook:
    """Optional ``emmy-ml`` PTX compiler hook with Merkle structural dedup."""

    def __init__(self) -> None:
        self._seen_hashes: set[str] = set()

    @staticmethod
    def is_available() -> bool:
        return (
            importlib.util.find_spec("emmy_ml") is not None
            or importlib.util.find_spec("emmy") is not None
        )

    def compile_or_skip(
        self,
        source: str,
        *,
        target_sm: str = "sm_90",
    ) -> EmmyCompileResult:
        """Deduplicate by Merkle AST hash and invoke ``emmy-ml`` only when installed."""
        digest = merkle_ast_hash(source)
        if digest in self._seen_hashes:
            return EmmyCompileResult(
                available=self.is_available(),
                skipped=True,
                deduplicated=True,
                merkle_hash=digest,
                notes="skipped duplicate candidate matching prior Merkle AST hash",
            )
        self._seen_hashes.add(digest)

        if not self.is_available():
            return EmmyCompileResult(
                available=False,
                skipped=True,
                deduplicated=False,
                merkle_hash=digest,
                notes="emmy-ml not installed; skipped optional PTX lowering cleanly",
            )

        mod_name = "emmy_ml" if importlib.util.find_spec("emmy_ml") is not None else "emmy"
        mod = __import__(mod_name)
        compile_fn = getattr(mod, "compile_ptx", None)
        if not callable(compile_fn):
            return EmmyCompileResult(
                available=True,
                skipped=True,
                deduplicated=False,
                merkle_hash=digest,
                notes=f"{mod_name} does not expose compile_ptx; skipped",
            )
        ptx = str(compile_fn(source, target=target_sm))
        return EmmyCompileResult(
            available=True,
            skipped=False,
            deduplicated=False,
            merkle_hash=digest,
            ptx_source=ptx,
            notes=f"compiled via {mod_name}.compile_ptx ({target_sm})",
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
        return {
            "fork_id": self.fork_id,
            "op_family": self.op_family,
            "merkle_hash": self.merkle_hash,
            "status": self.status,
            "error_class": self.error_class,
            "speedup": self.speedup,
            "candidate_us": self.candidate_us,
            "summary": self.summary,
            "created_at": self.created_at,
        }


class RunLocalBoard:
    """Live run-local message board holding only measured evidence from this run.

    Intentionally stores NO static pre-authored playbooks or handwritten hints;
    every fresh synthesis fork reads only verified runtime telemetry, failure
    classes, and current frontier timings recorded during this run.
    """

    def __init__(self, board_path: str | Path | None = None) -> None:
        self.board_path = Path(board_path).expanduser() if board_path is not None else None
        self.entries: list[BoardEntry] = []

    def post(self, entry: BoardEntry) -> None:
        stamped = BoardEntry(
            fork_id=entry.fork_id,
            op_family=entry.op_family,
            merkle_hash=entry.merkle_hash,
            status=entry.status,
            error_class=entry.error_class,
            speedup=entry.speedup,
            candidate_us=entry.candidate_us,
            summary=entry.summary,
            created_at=entry.created_at or datetime.now(UTC).isoformat(),
        )
        self.entries.append(stamped)
        if self.board_path is not None:
            self.board_path.parent.mkdir(parents=True, exist_ok=True)
            with self.board_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(stamped.as_dict(), separators=(",", ":")) + "\n")

    def render_frontier(self, *, max_entries: int = 8) -> str:
        """Render concise measured frontier + recent failures for a fresh fork context."""
        if not self.entries:
            return "Run-local board: no measured candidates yet."
        passing = [e for e in self.entries if e.status == "PASS" and e.speedup is not None]
        passing.sort(key=lambda e: -(e.speedup or 0.0))
        lines: list[str] = ["Run-local measured evidence board:"]
        if passing:
            best = passing[0]
            lines.append(
                f"- Best verified kernel: fork={best.fork_id} speedup={best.speedup:.3f}x "
                f"latency_us={best.candidate_us} hash={best.merkle_hash[:12]}"
            )
        recent = self.entries[-max_entries:]
        for item in recent:
            lines.append(
                f"- [{item.status}] fork={item.fork_id} err={item.error_class or 'none'} "
                f"speedup={item.speedup} note={item.summary}"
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
        return {
            "run_id": self.run_id,
            "op_family": self.op_family,
            "task_id": self.task_id,
            "prompt": self.prompt,
            "passing_kernel": self.passing_kernel,
            "failing_kernel": self.failing_kernel,
            "error_class": self.error_class,
            "speedup": self.speedup,
            "candidate_us": self.candidate_us,
            "baseline_us": self.baseline_us,
            "isolation_mode": self.isolation_mode,
            "verified": self.verified,
            "merkle_hash": self.merkle_hash,
        }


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
    """Fork-and-Flush kernel synthesizer with live run-local board and Forge streaming.

    Each fork receives a clean, flushed prompt constructed strictly from the
    target op specification plus the current run-local board summary (zero
    accumulated conversation drift and zero static playbooks). Every verified
    attempt is posted to the board and appended to ``forge_trajectories.jsonl``.
    """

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
        """Build a flushed fork prompt from the op spec and live run-local evidence."""
        frontier = self.board.render_frontier()
        return (
            f"Target op family: {op_family}\n"
            f"Fork index: {fork_index}\n"
            f"Specification:\n{op_spec.strip()}\n\n"
            f"{frontier}\n\n"
            f"Write a standalone optimized GPU kernel defining `run_kernel` that passes "
            f"strict parent-graded parity and minimizes HBM traffic."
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
        """Execute ``num_forks`` flushed synthesis forks and stream Forge trajectories."""
        best_source: str | None = None
        best_speedup: float | None = None
        best_us: float | None = None
        best_receipt: VerificationReceipt | None = None
        last_failing_source: str | None = None

        unique_count = 0
        dup_count = 0
        passing_count = 0
        trajectories: list[ForgeTrajectoryRecord] = []

        for fork_idx in range(max(1, int(num_forks))):
            fork_id = f"fork-{fork_idx:03d}"
            prompt = self.build_fork_prompt(
                op_family=op_family,
                op_spec=op_spec,
                fork_index=fork_idx,
            )
            candidate_source = str(generator_fn(prompt, fork_idx) or "")
            m_hash = merkle_ast_hash(candidate_source)
            if not candidate_source.strip() or m_hash in self._seen_hashes:
                dup_count += 1
                self.board.post(
                    BoardEntry(
                        fork_id=fork_id,
                        op_family=op_family,
                        merkle_hash=m_hash,
                        status="DUPLICATE",
                        error_class="duplicate_candidate",
                        speedup=None,
                        candidate_us=None,
                        summary="deduplicated via Merkle AST hash before verification",
                    )
                )
                continue

            self._seen_hashes.add(m_hash)
            unique_count += 1

            # Optional stage-2 PTX lowering check (clean no-op when emmy-ml is absent).
            _ptx_res = self.emmy_hook.compile_or_skip(candidate_source)

            receipt = verify_fn(candidate_source)
            timing = receipt.timing
            speedup = timing.speedup if (timing and timing.valid) else None
            cand_us = timing.candidate_us if (timing and timing.valid) else None
            base_us = timing.baseline_us if timing else None

            if receipt.correct and receipt.status == "PASS" and timing and timing.valid:
                passing_count += 1
                self.board.post(
                    BoardEntry(
                        fork_id=fork_id,
                        op_family=op_family,
                        merkle_hash=m_hash,
                        status="PASS",
                        error_class="",
                        speedup=speedup,
                        candidate_us=cand_us,
                        summary=f"verified ({receipt.isolation_mode}); speedup={speedup}",
                    )
                )
                is_better = (
                    best_us is None
                    or (cand_us is not None and cand_us < best_us)
                    or (speedup is not None and (best_speedup is None or speedup > best_speedup))
                )
                if is_better:
                    best_source = candidate_source
                    best_speedup = speedup
                    best_us = cand_us
                    best_receipt = receipt

                rec = ForgeTrajectoryRecord(
                    run_id=self.run_id,
                    op_family=op_family,
                    task_id=task_id,
                    prompt=prompt,
                    passing_kernel=candidate_source,
                    failing_kernel=last_failing_source,
                    error_class="",
                    speedup=speedup,
                    candidate_us=cand_us,
                    baseline_us=base_us,
                    isolation_mode=receipt.isolation_mode,
                    verified=True,
                    merkle_hash=m_hash,
                )
            else:
                last_failing_source = candidate_source
                err_cls = receipt.error_class or (timing.reason if timing else "verification_failed")
                self.board.post(
                    BoardEntry(
                        fork_id=fork_id,
                        op_family=op_family,
                        merkle_hash=m_hash,
                        status=receipt.status,
                        error_class=err_cls,
                        speedup=None,
                        candidate_us=None,
                        summary=receipt.error_message[:200],
                    )
                )
                rec = ForgeTrajectoryRecord(
                    run_id=self.run_id,
                    op_family=op_family,
                    task_id=task_id,
                    prompt=prompt,
                    passing_kernel=best_source,
                    failing_kernel=candidate_source,
                    error_class=err_cls,
                    speedup=None,
                    candidate_us=None,
                    baseline_us=base_us,
                    isolation_mode=receipt.isolation_mode,
                    verified=False,
                    merkle_hash=m_hash,
                )

            trajectories.append(rec)
            self._append_trajectory(rec)

        return SynthesisReport(
            run_id=self.run_id,
            op_family=op_family,
            forks_run=max(1, int(num_forks)),
            unique_candidates=unique_count,
            duplicates_skipped=dup_count,
            passing_candidates=passing_count,
            best_source=best_source,
            best_speedup=best_speedup,
            best_latency_us=best_us,
            best_receipt=best_receipt,
            board_path=str(self.board.board_path) if self.board.board_path else None,
            trajectories_path=str(self.trajectories_path),
            trajectories=trajectories,
        )

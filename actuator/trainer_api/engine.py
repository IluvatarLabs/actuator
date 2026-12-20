"""Interactive LoRA trainer session engine (lazy-torch ``LoraTrainerSession`` + pure-Python mock).

Zero top-level ``torch``, ``transformers``, or ``peft`` imports!

Key invariants:
1. **Atomic ``forward_backward`` rollback:** pending gradients are snapshotted before
   micro-batching and restored intact if any micro-batch raises an error or OOM. Only an
   ``optim_step`` failure invalidates session weight state.
2. **Zero-copy / immutable adapter switching:** ``weights`` accepts ``"current"``, ``"base"``,
   ``"initial"``, or ``"snapshot:<seq>"`` without mutating active LoRA weights.
3. **All 13 losses supported identically** across both ``MockTrainerSession`` (for zero-torch
   testing and protocol verification) and ``LoraTrainerSession`` (real PyTorch + PEFT GPUs).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.trainer_api.losses import LossInputs, compute_loss_reference, compute_loss_torch
from actuator.trainer_api.protocol import (
    CreateSessionRequest,
    Datum,
    ExportRequest,
    ForwardBackwardRequest,
    ForwardRequest,
    OptimStepRequest,
    ProtocolError,
    SampleCompletion,
    SampleRequest,
    SaveStateRequest,
    SnapshotNotFoundError,
    SnapshotRequest,
    decode_tensor_1d,
    encode_tensor,
    parse_weight_selector,
    resolve_sample_prompts,
)
from actuator.trainer_api.vllm_ipc import (
    IPCClosedError,
    IPCError,
    VllmWorkerClient,
    VllmWorkerConfig,
)

__all__ = [
    "DEFAULT_MAX_SNAPSHOTS",
    "BaseTrainerSession",
    "LoraTrainerSession",
    "MockTrainerSession",
    "SessionCorruptedError",
    "create_trainer_session",
]

DEFAULT_MAX_SNAPSHOTS = 8
_TOKEN_WEIGHTED_LOSSES: frozenset[str] = frozenset(
    {
        "cross_entropy",
        "importance_sampling",
        "ppo",
        "grpo_kl",
        "cispo",
        "dro",
        "stable_reinforce",
        "kl_anchor",
    }
)
_SUM_METRICS: frozenset[str] = frozenset(
    {"token_weight_sum", "desirable_count", "undesirable_count"}
)


class SessionCorruptedError(ActuatorRefusal):
    """Raised when a prior ``optim_step`` failure invalidated trainer session weights."""

    def __init__(self, message: str, *, facts: Mapping[str, Any] | None = None) -> None:
        super().__init__(message, code="runtime_failed", facts=facts)


def _datum_to_loss_inputs(datum: Datum, logprobs: list[float]) -> LossInputs:
    n = len(logprobs)
    return LossInputs(
        logprobs=logprobs,
        weights=decode_tensor_1d(datum.weights, expected_len=n) if datum.weights else None,
        advantages=decode_tensor_1d(datum.advantages, expected_len=n) if datum.advantages else None,
        sampling_logprobs=(
            decode_tensor_1d(datum.sampling_logprobs, expected_len=n)
            if datum.sampling_logprobs
            else None
        ),
        ref_logprobs=(
            decode_tensor_1d(datum.ref_logprobs, expected_len=n) if datum.ref_logprobs else None
        ),
        linear_coeffs=(
            decode_tensor_1d(datum.linear_coeffs, expected_len=n) if datum.linear_coeffs else None
        ),
        pair_role=datum.pair_role,
        pair_id=datum.pair_id,
    )


def _datum_pairs(datum: Datum) -> tuple[list[int], list[int]]:
    """Return aligned ``(input_tokens, target_tokens)`` for causal next-token scoring."""
    if datum.target_tokens is not None:
        n = len(datum.target_tokens)
        return list(datum.tokens[:n]), list(datum.target_tokens)
    return list(datum.tokens[:-1]), list(datum.tokens[1:])


def _micro_batches(items: Sequence[Datum], micro_batch_size: int | None) -> list[list[Datum]]:
    if micro_batch_size is None or micro_batch_size >= len(items):
        return [list(items)]
    return [list(items[i : i + micro_batch_size]) for i in range(0, len(items), micro_batch_size)]


def _micro_batches_for_loss(
    items: Sequence[Datum],
    micro_batch_size: int | None,
    loss_name: str,
) -> list[list[Datum]]:
    """Split ``items`` into micro-batches without breaking chosen/rejected preference pairs."""
    if micro_batch_size is None or micro_batch_size >= len(items):
        return [list(items)]
    if loss_name in ("simpo", "orpo"):
        # Group pairs together so no preference pair is split across micro-batches.
        by_id: dict[str, list[Datum]] = {}
        unkeyed: list[Datum] = []
        for d in items:
            if d.pair_id is not None:
                by_id.setdefault(d.pair_id, []).append(d)
            else:
                unkeyed.append(d)
        pair_units: list[list[Datum]] = []
        for group in by_id.values():
            pair_units.append(group)
        for i in range(0, len(unkeyed), 2):
            pair_units.append(unkeyed[i : i + 2])
        pairs_per_mb = max(1, micro_batch_size // 2)
        out: list[list[Datum]] = []
        for i in range(0, len(pair_units), pairs_per_mb):
            chunk: list[Datum] = []
            for unit in pair_units[i : i + pairs_per_mb]:
                chunk.extend(unit)
            if chunk:
                out.append(chunk)
        return out or [list(items)]
    return _micro_batches(items, micro_batch_size)


def _datum_weight_sum(datum: Datum) -> float:
    if datum.weights is None:
        return float(datum.scored_len)
    return float(sum(decode_tensor_1d(datum.weights, expected_len=datum.scored_len)))


def _compute_microbatch_weights(
    loss_name: str,
    batches: Sequence[Sequence[Datum]],
    loss_config: Mapping[str, Any],
) -> list[float]:
    """Compute exact per-micro-batch backward/loss weights preserving full-batch equivalence.

    - ``linear`` (default ``normalize_by_weights=False``, used by client ``CustomLoss``):
      ``1.0`` per micro-batch because client coefficients already carry full-batch scaling.
    - Token-weight-averaged losses (``cross_entropy``, ``ppo``, ``grpo_kl``, ``cispo``,
      ``importance_sampling``, ``dro``, ``stable_reinforce``, ``kl_anchor``, or ``linear``
      with ``normalize_by_weights=True``): exact ``micro_weight_sum / total_weight_sum``
      so unequal sequence lengths and token masks match full-batch gradients identically.
    - Sequence/pair-averaged losses (``simpo``, ``orpo``, ``kto``, ``npo``):
      ``len(mb) / total_items``.
    """
    if loss_name == "linear":
        if bool(loss_config.get("normalize_by_weights", False)):
            mb_w = [sum(_datum_weight_sum(d) for d in mb) for mb in batches]
            total_w = sum(mb_w)
            return [(w / total_w) if total_w > 0.0 else 0.0 for w in mb_w]
        return [1.0] * len(batches)
    if loss_name in _TOKEN_WEIGHTED_LOSSES:
        mb_w = [sum(_datum_weight_sum(d) for d in mb) for mb in batches]
        total_w = sum(mb_w)
        return [(w / total_w) if total_w > 0.0 else 0.0 for w in mb_w]
    total_items = sum(len(mb) for mb in batches)
    if total_items <= 0:
        return [0.0] * len(batches)
    return [float(len(mb)) / float(total_items) for mb in batches]


def _merge_microbatch_metrics(
    loss_name: str,
    per_mb_metrics: Sequence[Mapping[str, float]],
    mb_weights: Sequence[float],
    total_loss: float,
) -> dict[str, float]:
    merged: dict[str, float] = {}
    coeff_sq = 0.0
    has_coeff_norm = False
    for metrics, w in zip(per_mb_metrics, mb_weights):
        for k, v in metrics.items():
            fv = float(v)
            if k in _SUM_METRICS:
                merged[k] = merged.get(k, 0.0) + fv
            elif k == "coeff_l2_norm":
                coeff_sq += (fv * w) ** 2
                has_coeff_norm = True
            else:
                merged[k] = merged.get(k, 0.0) + fv * w
    if has_coeff_norm:
        merged["coeff_l2_norm"] = math.sqrt(coeff_sq)
    if loss_name == "cross_entropy":
        merged["nll"] = total_loss
        merged["perplexity"] = math.exp(min(max(total_loss, -50.0), 50.0))
    elif loss_name == "linear":
        merged["linear_loss"] = total_loss
    return merged


def _resolve_confined_path(base_dir: Path, raw_path: str, *, field_name: str) -> Path:
    """Resolve ``raw_path`` strictly inside ``base_dir``, rejecting traversals & symlink escapes."""
    text = str(raw_path or "").strip()
    if not text or "\x00" in text:
        raise ProtocolError(
            f"{field_name} path must be a non-empty valid path.",
            status_code=400,
            facts={"field": field_name},
        )
    if text.startswith("~"):
        raise ProtocolError(
            f"{field_name} path {raw_path!r} must not use '~' expansion outside session work_dir.",
            status_code=403,
            facts={"field": field_name, "path": raw_path},
        )

    base_dir.mkdir(parents=True, exist_ok=True)
    root = Path(os.path.realpath(base_dir))
    raw_p = Path(text)
    if ".." in raw_p.parts:
        raise ProtocolError(
            f"{field_name} path {raw_path!r} must not contain '..' traversal segments.",
            status_code=403,
            facts={"field": field_name, "path": raw_path},
        )

    candidate = raw_p if raw_p.is_absolute() else (root / raw_p)
    resolved = Path(os.path.realpath(candidate))
    if not resolved.is_relative_to(root):
        raise ProtocolError(
            f"{field_name} path {raw_path!r} escapes session work_dir.",
            status_code=403,
            facts={"field": field_name, "path": raw_path},
        )

    # Walk every component under root to ensure no intermediate symlink escapes work_dir.
    if not raw_p.is_absolute():
        cur = root
        for part in raw_p.parts:
            cur = cur / part
            if cur.is_symlink():
                target_real = Path(os.path.realpath(cur))
                if not target_real.is_relative_to(root):
                    raise ProtocolError(
                        f"{field_name} path {raw_path!r} traverses a symlink outside session work_dir.",
                        status_code=403,
                        facts={"field": field_name, "path": raw_path},
                    )
    return resolved


def _trim_generated_tokens(
    gen_ids: Sequence[int],
    *,
    stop_token_ids: Sequence[int],
) -> tuple[list[int], str]:
    """Trim a generated sequence at the first stop/EOS token so trailing padding is never returned."""
    stop_set = {int(t) for t in stop_token_ids}
    out: list[int] = []
    for tok in gen_ids:
        itok = int(tok)
        out.append(itok)
        if stop_set and itok in stop_set:
            return out, "stop"
    return out, "length"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return hashlib.sha256(raw).hexdigest()


class BaseTrainerSession:
    """Common contract implemented by both ``MockTrainerSession`` and ``LoraTrainerSession``."""

    def __init__(
        self,
        session_id: str,
        config: CreateSessionRequest,
        *,
        work_dir: Path | None = None,
        vllm_client: VllmWorkerClient | None = None,
        auto_start_vllm: bool = True,
    ) -> None:
        self.session_id = str(session_id)
        self.config = config
        self._owns_work_dir = work_dir is None
        if work_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix=f"actuator-tapi-{self.session_id}-")
            self.work_dir = Path(self._tmp_dir.name)
        else:
            self._tmp_dir = None
            self.work_dir = Path(work_dir)
            self.work_dir.mkdir(parents=True, exist_ok=True)
        self.vllm_client = vllm_client
        self._owns_vllm = False
        self._vllm_configured: bool = (vllm_client is not None) or bool(self.config.vllm_enabled)
        self._auto_sync_sampler: bool = bool(self.config.vllm_config.get("auto_sync", True))
        self.sampler_synced_step: int | None = None
        self.synced_snapshots: set[int] = set()
        self._initial_synced_to_vllm: bool = False
        self._max_snapshots: int = max(1, int(getattr(config, "max_snapshots", DEFAULT_MAX_SNAPSHOTS)))
        self.step: int = 0
        self.pending_micro_batches: int = 0
        self.pending_tokens: int = 0
        self._state_valid: bool = True
        self._closed: bool = False
        self._snapshots: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._state_lock = threading.RLock()
        self._meta_lock = threading.Lock()
        self._status_cache: dict[str, Any] = {}
        self._refresh_status_cache()

        if auto_start_vllm:
            try:
                self._start_vllm_worker()
            except Exception:
                self.close()
                raise

    def _start_vllm_worker(self) -> None:
        """Spawn and start the configured vLLM IPC worker (called AFTER model loads cleanly)."""
        if self.vllm_client is not None or not self.config.vllm_enabled:
            return
        vcfg = dict(self.config.vllm_config)
        if "trust_remote_code" in vcfg:
            raise ValueError(
                "vLLM config key 'trust_remote_code' is strictly forbidden for security."
            )
        worker_mode = str(
            vcfg.pop("worker_mode", "mock" if self.config.backend == "mock" else "vllm")
        )
        self._auto_sync_sampler = bool(vcfg.pop("auto_sync", True))
        allowed_cfg_fields = {
            "gpu_memory_utilization",
            "tensor_parallel_size",
            "max_model_len",
            "max_lora_rank",
            "max_loras",
            "enable_lora",
            "logprobs_mode",
            "coalesce_window_ms",
            "max_coalesced_batch",
            "vocab_size",
            "extra_engine_kwargs",
        }
        unknown = sorted(set(vcfg.keys()) - allowed_cfg_fields)
        if unknown:
            raise ValueError(
                f"Unknown vllm_config keys {unknown}; allowed: {sorted(allowed_cfg_fields)}."
            )
        wcfg = VllmWorkerConfig(
            model=self.config.model,
            worker_mode=worker_mode,
            vocab_size=int(vcfg.pop("vocab_size", self.config.vocab_size)),
            **vcfg,
        )
        client = VllmWorkerClient(wcfg)
        client.start()
        self.vllm_client = client
        self._owns_vllm = True
        self._refresh_status_cache()

    def _refresh_status_cache(self) -> None:
        """Update lightweight lock-free status snapshot so status reads never wait on training."""
        with self._meta_lock:
            self._status_cache = {
                "session_id": self.session_id,
                "model": self.config.model,
                "backend": self.config.backend,
                "step": self.step,
                "state_valid": self._state_valid,
                "pending_micro_batches": self.pending_micro_batches,
                "pending_tokens": self.pending_tokens,
                "snapshots": sorted(self._snapshots.keys()),
                "sampler_synced_step": self.sampler_synced_step,
                "synced_snapshots": sorted(self.synced_snapshots),
            }

    @staticmethod
    def _validate_token_ids_in_vocab(
        tokens: Sequence[int],
        *,
        field_name: str,
        vocab_size: int,
    ) -> None:
        for idx, tok in enumerate(tokens):
            if tok < 0 or tok >= vocab_size:
                raise ProtocolError(
                    f"{field_name}[{idx}] token ID {tok} is out of vocabulary bounds [0, {vocab_size}).",
                    status_code=400,
                    code="refused",
                    facts={
                        "field": field_name,
                        "index": idx,
                        "token_id": tok,
                        "vocab_size": vocab_size,
                    },
                )

    def _validate_data_token_bounds(self, data: Sequence[Datum], vocab_size: int) -> None:
        for d_idx, datum in enumerate(data):
            self._validate_token_ids_in_vocab(
                datum.tokens, field_name=f"data[{d_idx}].tokens", vocab_size=vocab_size
            )
            if datum.target_tokens is not None:
                self._validate_token_ids_in_vocab(
                    datum.target_tokens,
                    field_name=f"data[{d_idx}].target_tokens",
                    vocab_size=vocab_size,
                )

    def _require_vllm_alive(self) -> VllmWorkerClient:
        if self.vllm_client is None or not self.vllm_client.is_running:
            raise ProtocolError(
                f"Configured vLLM sampler worker for session {self.session_id!r} is dead or unavailable.",
                status_code=503,
                code="service_unavailable",
                facts={"session_id": self.session_id, "vllm_attached": False},
            )
        return self.vllm_client

    def _sync_current_adapter_to_vllm(self) -> int:
        raise NotImplementedError

    def _sync_initial_adapter_to_vllm(self) -> None:
        raise NotImplementedError

    def _on_snapshot_evicted(self, snap_seq: int, snap_info: Mapping[str, Any]) -> None:
        if snap_seq in self.synced_snapshots:
            self.synced_snapshots.discard(snap_seq)
            if self.vllm_client is not None and self.vllm_client.is_running:
                try:
                    self.vllm_client.unload_lora(f"snapshot:{snap_seq}")
                except Exception:
                    pass
        snap_dir = snap_info.get("adapter_dir")
        if snap_dir:
            shutil.rmtree(snap_dir, ignore_errors=True)

    def _evict_snapshots_if_needed(self) -> None:
        while len(self._snapshots) > self._max_snapshots:
            evicted_seq, evicted_info = self._snapshots.popitem(last=False)
            self._on_snapshot_evicted(evicted_seq, evicted_info)

    def _dispatch_vllm_sample(
        self,
        req: SampleRequest,
        prompts: list[list[int]],
    ) -> dict[str, Any]:
        """Dispatch sampling strictly to the configured vLLM worker (never silently falling back)."""
        kind, snap_seq = parse_weight_selector(req.weights)
        step_suffix: str | None = None
        with self._state_lock:
            self._require_valid()
            if kind == "snapshot":
                assert snap_seq is not None
                snap = self._snapshots.get(snap_seq)
                if snap is None:
                    raise SnapshotNotFoundError(
                        f"Unknown snapshot selector {req.weights!r}; "
                        f"available snapshots: {sorted(self._snapshots)}.",
                        facts={"weights": req.weights},
                    )
                self._snapshots.move_to_end(snap_seq)
                worker = self._require_vllm_alive()
                if snap_seq not in self.synced_snapshots:
                    if not self._auto_sync_sampler:
                        raise ProtocolError(
                            f"Snapshot {req.weights!r} has not been synced to the vLLM sampler.",
                            status_code=409,
                            code="refused",
                            facts={"weights": req.weights, "synced_snapshots": sorted(self.synced_snapshots)},
                        )
                    try:
                        worker.load_lora(req.weights, snap["adapter_dir"])
                    except (IPCClosedError, IPCError) as exc:
                        raise ProtocolError(
                            f"vLLM sampler worker failed while syncing {req.weights!r}: {exc}",
                            status_code=503,
                            code="service_unavailable",
                            facts={"session_id": self.session_id},
                        ) from exc
                    self.synced_snapshots.add(snap_seq)
                    self._refresh_status_cache()
                step_suffix = f"@step={snap['step']}"
            elif kind == "current":
                worker = self._require_vllm_alive()
                if self.sampler_synced_step != self.step:
                    if not self._auto_sync_sampler:
                        raise ProtocolError(
                            f"vLLM sampler is at step {self.sampler_synced_step}, behind trainer "
                            f"current step {self.step}. Call snapshot(sync_sampler=True) first.",
                            status_code=409,
                            code="refused",
                            facts={
                                "error_detail": "sampler_behind_current_step",
                                "sampler_synced_step": self.sampler_synced_step,
                                "current_step": self.step,
                            },
                        )
                    try:
                        synced_step = self._sync_current_adapter_to_vllm()
                    except (IPCClosedError, IPCError) as exc:
                        raise ProtocolError(
                            f"vLLM sampler worker failed while syncing current weights: {exc}",
                            status_code=503,
                            code="service_unavailable",
                            facts={"session_id": self.session_id},
                        ) from exc
                    step_suffix = f"@step={synced_step}"
                else:
                    step_suffix = f"@step={self.sampler_synced_step}"
            elif kind == "initial":
                worker = self._require_vllm_alive()
                if not self._initial_synced_to_vllm:
                    try:
                        self._sync_initial_adapter_to_vllm()
                    except (IPCClosedError, IPCError) as exc:
                        raise ProtocolError(
                            f"vLLM sampler worker failed while syncing initial weights: {exc}",
                            status_code=503,
                            code="service_unavailable",
                            facts={"session_id": self.session_id},
                        ) from exc
                step_suffix = "@step=0"
            else:
                # kind == "base"
                worker = self._require_vllm_alive()
                step_suffix = None

        try:
            raw_comps = worker.sample(
                prompts,
                weights=req.weights,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                n=req.n,
                stop_token_ids=req.stop_token_ids,
                seed=req.seed,
                return_logprobs=req.return_logprobs,
                logprobs_mode=req.logprobs_mode,
            )
        except KeyError as exc:
            raise SnapshotNotFoundError(str(exc), facts={"weights": req.weights}) from exc
        except (IPCClosedError, IPCError) as exc:
            raise ProtocolError(
                f"vLLM sampler worker failed during sample: {exc}",
                status_code=503,
                code="service_unavailable",
                facts={"session_id": self.session_id},
            ) from exc

        completions = []
        for c in raw_comps:
            raw_ver = str(c.get("weights_version") or req.weights)
            real_ver = f"{raw_ver}{step_suffix}" if step_suffix is not None else raw_ver
            completions.append(
                SampleCompletion.from_tokens(
                    prompt_token_ids=c["prompt_token_ids"],
                    token_ids=c["token_ids"],
                    logprobs_values=c.get("logprobs"),
                    finish_reason=c.get("finish_reason", "length"),
                    weights_version=real_ver,
                ).to_dict()
            )
        return {
            "session_id": self.session_id,
            "weights": req.weights,
            "logprobs_mode": req.logprobs_mode,
            "completions": completions,
        }

    def _require_valid(self) -> None:
        if self._closed:
            raise ProtocolError(f"Session {self.session_id!r} is closed.", status_code=410)
        if not self._state_valid:
            raise SessionCorruptedError(
                f"Session {self.session_id!r} weight state was invalidated by a failed optim_step; "
                "close this session and restore from a saved state or snapshot.",
                facts={"session_id": self.session_id, "step": self.step},
            )

    def status_dict(self) -> dict[str, Any]:
        """Return session status without acquiring the training/compute lock."""
        with self._meta_lock:
            snap = dict(self._status_cache)
        snap["vllm_attached"] = self.vllm_client is not None and self.vllm_client.is_running
        return snap

    def forward_backward(self, req: ForwardBackwardRequest) -> dict[str, Any]:
        raise NotImplementedError

    def forward(self, req: ForwardRequest) -> dict[str, Any]:
        raise NotImplementedError

    def optim_step(self, req: OptimStepRequest) -> dict[str, Any]:
        raise NotImplementedError

    def snapshot(self, req: SnapshotRequest) -> dict[str, Any]:
        raise NotImplementedError

    def save_state(self, req: SaveStateRequest) -> dict[str, Any]:
        raise NotImplementedError

    def export(self, req: ExportRequest) -> dict[str, Any]:
        raise NotImplementedError

    def sample(self, req: SampleRequest) -> dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        if self._owns_vllm and self.vllm_client is not None:
            self.vllm_client.close()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()


# ---------------------------------------------------------------------------
# Pure-Python Trainable LoRA Backend (Zero PyTorch Required)
# ---------------------------------------------------------------------------


class MockTrainerSession(BaseTrainerSession):
    """Pure-Python trainable low-rank LoRA bigram LM for zero-torch protocol & E2E verification.

    Computes exact logits ``W_base @ h + (alpha/r) * B @ (A @ h)``, exact log-softmax, exact
    analytical backward into ``(grad_A, grad_B)``, real AdamW updates with L2 gradient clipping,
    atomic pending-gradient rollback on micro-batch OOM/error, and immutable adapter snapshots.
    """

    def __init__(
        self,
        session_id: str,
        config: CreateSessionRequest,
        *,
        work_dir: Path | None = None,
        vllm_client: VllmWorkerClient | None = None,
    ) -> None:
        super().__init__(
            session_id,
            config,
            work_dir=work_dir,
            vllm_client=vllm_client,
            auto_start_vllm=False,
        )
        self.vocab_size = max(8, int(config.vocab_size))
        self.hidden_dim = 8
        self.rank = max(1, min(int(config.lora_rank), self.hidden_dim))
        self.scale = float(config.lora_alpha) / float(self.rank)

        rng = random.Random(int(config.seed))
        # Frozen base embeddings E[tok][d] and base head W_base[v][d].
        self._embed: list[list[float]] = [
            [rng.uniform(-0.4, 0.4) for _ in range(self.hidden_dim)]
            for _ in range(self.vocab_size)
        ]
        self._w0: list[list[float]] = [
            [rng.uniform(-0.3, 0.3) for _ in range(self.hidden_dim)]
            for _ in range(self.vocab_size)
        ]
        # LoRA A (rank x hidden_dim) initialized from seed; B (vocab x rank) zero-initialized
        # so at step 0, current == initial == base (matching standard LoRA init).
        self._lora_a: list[list[float]] = [
            [rng.uniform(-0.25, 0.25) for _ in range(self.hidden_dim)]
            for _ in range(self.rank)
        ]
        self._lora_b: list[list[float]] = [
            [0.0 for _ in range(self.rank)] for _ in range(self.vocab_size)
        ]
        self._initial_adapter = self._clone_adapter()

        # Accumulated gradients & AdamW moments.
        self._grad_a: list[list[float]] = [
            [0.0 for _ in range(self.hidden_dim)] for _ in range(self.rank)
        ]
        self._grad_b: list[list[float]] = [
            [0.0 for _ in range(self.rank)] for _ in range(self.vocab_size)
        ]
        self._m_a = [[0.0] * self.hidden_dim for _ in range(self.rank)]
        self._v_a = [[0.0] * self.hidden_dim for _ in range(self.rank)]
        self._m_b = [[0.0] * self.rank for _ in range(self.vocab_size)]
        self._v_b = [[0.0] * self.rank for _ in range(self.vocab_size)]
        self._adam_t = 0
        try:
            self._start_vllm_worker()
        except Exception:
            self.close()
            raise

    def _clone_adapter(self) -> tuple[list[list[float]], list[list[float]]]:
        return ([row[:] for row in self._lora_a], [row[:] for row in self._lora_b])

    def _resolve_adapter(
        self, weights: str
    ) -> tuple[list[list[float]] | None, list[list[float]] | None, str]:
        kind, snap_seq = parse_weight_selector(weights)
        if kind == "current":
            return self._lora_a, self._lora_b, f"current@step={self.step}"
        if kind == "base":
            return None, None, "base"
        if kind == "initial":
            return self._initial_adapter[0], self._initial_adapter[1], "initial"
        assert snap_seq is not None
        snap = self._snapshots.get(snap_seq)
        if snap is None:
            raise SnapshotNotFoundError(
                f"Unknown snapshot selector {weights!r}; available snapshots: {sorted(self._snapshots)}.",
                facts={"weights": weights},
            )
        self._snapshots.move_to_end(snap_seq)
        return snap["adapter"][0], snap["adapter"][1], f"snapshot:{snap_seq}@step={snap['step']}"

    def _write_adapter_dir(
        self,
        out_dir: Path,
        lora_a: list[list[float]],
        lora_b: list[list[float]],
        *,
        step: int,
        seq: int | None = None,
    ) -> str:
        digest = self._adapter_sha256(lora_a, lora_b)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_doc: dict[str, Any] = {
            "peft_type": "LORA",
            "r": self.rank,
            "lora_alpha": self.config.lora_alpha,
            "base_model_name_or_path": self.config.model,
            "step": step,
        }
        if seq is not None:
            cfg_doc["seq"] = seq
        _atomic_write_json(out_dir / "adapter_config.json", cfg_doc)
        _atomic_write_json(
            out_dir / "adapter_weights.json",
            {"lora_a": lora_a, "lora_b": lora_b, "sha256": digest, "step": step},
        )
        return digest

    def _sync_current_adapter_to_vllm(self) -> int:
        worker = self._require_vllm_alive()
        sync_dir = self.work_dir / "sync" / f"current_step_{self.step}"
        self._write_adapter_dir(sync_dir, self._lora_a, self._lora_b, step=self.step)
        worker.load_lora("current", sync_dir)
        self.sampler_synced_step = self.step
        self._refresh_status_cache()
        return self.step

    def _sync_initial_adapter_to_vllm(self) -> None:
        worker = self._require_vllm_alive()
        init_dir = self.work_dir / "sync" / "initial"
        self._write_adapter_dir(
            init_dir, self._initial_adapter[0], self._initial_adapter[1], step=0
        )
        worker.load_lora("initial", init_dir)
        self._initial_synced_to_vllm = True

    def _token_logits(
        self,
        prev_tok: int,
        lora_a: list[list[float]] | None,
        lora_b: list[list[float]] | None,
    ) -> tuple[list[float], list[float], list[float]]:
        h = self._embed[prev_tok]
        d = self.hidden_dim
        v_size = self.vocab_size
        ah: list[float] = []
        if lora_a is not None and lora_b is not None:
            ah = [
                sum(lora_a[r][j] * h[j] for j in range(d)) for r in range(self.rank)
            ]
            logits = [
                sum(self._w0[v][j] * h[j] for j in range(d))
                + self.scale * sum(lora_b[v][r] * ah[r] for r in range(self.rank))
                for v in range(v_size)
            ]
        else:
            logits = [sum(self._w0[v][j] * h[j] for j in range(d)) for v in range(v_size)]
        return logits, h, ah

    @staticmethod
    def _log_softmax(logits: Sequence[float]) -> tuple[list[float], list[float]]:
        max_l = max(logits)
        exps = [math.exp(x - max_l) for x in logits]
        z = sum(exps)
        log_z = max_l + math.log(z)
        probs = [e / z for e in exps]
        log_probs = [x - log_z for x in logits]
        return log_probs, probs

    def _adapter_sha256(
        self, lora_a: list[list[float]], lora_b: list[list[float]]
    ) -> str:
        payload = json.dumps({"a": lora_a, "b": lora_b}, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _snapshot_grads(self) -> tuple[list[list[float]], list[list[float]], int, int]:
        return (
            [row[:] for row in self._grad_a],
            [row[:] for row in self._grad_b],
            self.pending_micro_batches,
            self.pending_tokens,
        )

    def _restore_grads(
        self, snap: tuple[list[list[float]], list[list[float]], int, int]
    ) -> None:
        self._grad_a = [row[:] for row in snap[0]]
        self._grad_b = [row[:] for row in snap[1]]
        self.pending_micro_batches = snap[2]
        self.pending_tokens = snap[3]

    def _grad_l2_norm(self) -> float:
        sq = sum(g * g for row in self._grad_a for g in row) + sum(
            g * g for row in self._grad_b for g in row
        )
        return math.sqrt(sq)

    def forward(self, req: ForwardRequest) -> dict[str, Any]:
        with self._state_lock:
            self._require_valid()
            self._validate_data_token_bounds(req.data, self.vocab_size)
            lora_a, lora_b, version = self._resolve_adapter(req.weights)
            all_lps: list[list[float]] = []
            loss_inputs: list[LossInputs] = []
            for datum in req.data:
                in_toks, tgt_toks = _datum_pairs(datum)
                row_lps: list[float] = []
                for inp, tgt in zip(in_toks, tgt_toks):
                    logits, _, _ = self._token_logits(inp, lora_a, lora_b)
                    lsm, _ = self._log_softmax(logits)
                    row_lps.append(lsm[tgt])
                all_lps.append(row_lps)
                loss_inputs.append(_datum_to_loss_inputs(datum, row_lps))

            loss_val: float | None = None
            metrics: dict[str, float] = {}
            if req.loss is not None:
                res = compute_loss_reference(req.loss, loss_inputs, req.loss_config)
                loss_val = res.loss
                metrics = dict(res.metrics)

            out: dict[str, Any] = {
                "session_id": self.session_id,
                "step": self.step,
                "weights": req.weights,
                "weights_version": version,
                "loss": loss_val,
                "metrics": metrics,
            }
            if req.return_logprobs:
                out["logprobs"] = [encode_tensor(row, dtype="float32").to_dict() for row in all_lps]
            return out

    def forward_backward(self, req: ForwardBackwardRequest) -> dict[str, Any]:
        with self._state_lock:
            self._require_valid()
            self._validate_data_token_bounds(req.data, self.vocab_size)
            # Snapshot pending gradients BEFORE micro-batching for atomic rollback on error/OOM.
            grad_snapshot = self._snapshot_grads()
            batches = _micro_batches_for_loss(req.data, req.micro_batch_size, req.loss)
            mb_weights = _compute_microbatch_weights(req.loss, batches, req.loss_config)
            inject_oom_idx = req.loss_config.get("_inject_oom_at_microbatch")
            all_lps: list[list[float]] = []
            weighted_loss = 0.0
            per_mb_metrics: list[dict[str, float]] = []
            tokens_this_call = 0

            try:
                for mb_idx, (mb, mb_weight) in enumerate(zip(batches, mb_weights)):
                    if inject_oom_idx is not None and int(inject_oom_idx) == mb_idx:
                        raise ActuatorRefusal(
                            f"Simulated out-of-memory error at micro-batch {mb_idx}.",
                            code="out_of_memory",
                            facts={"micro_batch": mb_idx},
                        )
                    mb_lps: list[list[float]] = []
                    mb_caches: list[list[tuple[int, list[float], list[float], list[float]]]] = []
                    mb_inputs: list[LossInputs] = []
                    for datum in mb:
                        in_toks, tgt_toks = _datum_pairs(datum)
                        row_lps: list[float] = []
                        row_cache: list[tuple[int, list[float], list[float], list[float]]] = []
                        for inp, tgt in zip(in_toks, tgt_toks):
                            logits, h, ah = self._token_logits(inp, self._lora_a, self._lora_b)
                            lsm, probs = self._log_softmax(logits)
                            row_lps.append(lsm[tgt])
                            row_cache.append((tgt, h, ah, probs))
                        mb_lps.append(row_lps)
                        mb_caches.append(row_cache)
                        mb_inputs.append(_datum_to_loss_inputs(datum, row_lps))
                        tokens_this_call += len(row_lps)

                    res = compute_loss_reference(req.loss, mb_inputs, req.loss_config)
                    weighted_loss += res.loss * mb_weight
                    per_mb_metrics.append(dict(res.metrics))
                    mb_scale = float(req.accum_scale) * mb_weight

                    # Exact backward from dL/dlogp -> dL/dlogits -> (dA, dB).
                    for row_cache, row_grads in zip(mb_caches, res.grad_logprobs):
                        for (tgt_idx, h, ah, probs), g_lp in zip(row_cache, row_grads):
                            eff_g = g_lp * mb_scale
                            if eff_g == 0.0:
                                continue
                            # d(log_softmax[tgt]) / d(logits[v]) = 1[v == tgt] - probs[v]
                            # Accumulate dB[v][r] += scale * dlogits[v] * ah[r]
                            # and d_ah[r] = sum_v scale * dlogits[v] * B[v][r]
                            d_ah = [0.0] * self.rank
                            for v in range(self.vocab_size):
                                dlogit = eff_g * ((1.0 if v == tgt_idx else 0.0) - probs[v])
                                s_dl = self.scale * dlogit
                                b_row = self._lora_b[v]
                                gb_row = self._grad_b[v]
                                for r in range(self.rank):
                                    gb_row[r] += s_dl * ah[r]
                                    d_ah[r] += s_dl * b_row[r]
                            for r in range(self.rank):
                                ga_row = self._grad_a[r]
                                dr = d_ah[r]
                                for j in range(self.hidden_dim):
                                    ga_row[j] += dr * h[j]

                    self.pending_micro_batches += 1
                    self.pending_tokens += sum(len(r) for r in mb_lps)
                    all_lps.extend(mb_lps)
            except Exception:
                # Atomic rollback: restore exact prior pending gradients!
                self._restore_grads(grad_snapshot)
                self._refresh_status_cache()
                raise

            self._refresh_status_cache()
            merged_metrics = _merge_microbatch_metrics(
                req.loss, per_mb_metrics, mb_weights, weighted_loss
            )
            out: dict[str, Any] = {
                "session_id": self.session_id,
                "seq": req.seq,
                "step": self.step,
                "loss": weighted_loss,
                "loss_name": req.loss,
                "metrics": merged_metrics,
                "tokens_processed": tokens_this_call,
                "pending_micro_batches": self.pending_micro_batches,
                "pending_tokens": self.pending_tokens,
                "pending_grad_norm": self._grad_l2_norm(),
            }
            if req.return_logprobs:
                out["logprobs"] = [encode_tensor(row, dtype="float32").to_dict() for row in all_lps]
            return out

    def optim_step(self, req: OptimStepRequest) -> dict[str, Any]:
        with self._state_lock:
            self._require_valid()
            lr = (
                float(req.learning_rate)
                if req.learning_rate is not None
                else float(self.config.learning_rate)
            )
            max_gn = (
                float(req.max_grad_norm)
                if req.max_grad_norm is not None
                else float(self.config.max_grad_norm)
            )
            wd = (
                float(req.weight_decay)
                if req.weight_decay is not None
                else float(self.config.weight_decay)
            )
            grad_norm = self._grad_l2_norm()
            clip_coef = 1.0
            if max_gn > 0.0 and grad_norm > max_gn:
                clip_coef = max_gn / (grad_norm + 1e-12)

            try:
                self._adam_t += 1
                beta1, beta2, eps = 0.9, 0.999, 1e-8
                bc1 = 1.0 - (beta1 ** self._adam_t)
                bc2 = 1.0 - (beta2 ** self._adam_t)
                for r in range(self.rank):
                    for j in range(self.hidden_dim):
                        g = self._grad_a[r][j] * clip_coef
                        self._m_a[r][j] = beta1 * self._m_a[r][j] + (1.0 - beta1) * g
                        self._v_a[r][j] = beta2 * self._v_a[r][j] + (1.0 - beta2) * g * g
                        m_hat = self._m_a[r][j] / bc1
                        v_hat = self._v_a[r][j] / bc2
                        if wd > 0.0:
                            self._lora_a[r][j] *= 1.0 - lr * wd
                        self._lora_a[r][j] -= lr * m_hat / (math.sqrt(v_hat) + eps)

                for v in range(self.vocab_size):
                    for r in range(self.rank):
                        g = self._grad_b[v][r] * clip_coef
                        self._m_b[v][r] = beta1 * self._m_b[v][r] + (1.0 - beta1) * g
                        self._v_b[v][r] = beta2 * self._v_b[v][r] + (1.0 - beta2) * g * g
                        m_hat = self._m_b[v][r] / bc1
                        v_hat = self._v_b[v][r] / bc2
                        if wd > 0.0:
                            self._lora_b[v][r] *= 1.0 - lr * wd
                        self._lora_b[v][r] -= lr * m_hat / (math.sqrt(v_hat) + eps)

                self.step += 1
                if req.zero_grad:
                    self._grad_a = [[0.0] * self.hidden_dim for _ in range(self.rank)]
                    self._grad_b = [[0.0] * self.rank for _ in range(self.vocab_size)]
                    self.pending_micro_batches = 0
                    self.pending_tokens = 0
            except Exception:
                self._state_valid = False
                self._refresh_status_cache()
                raise

            self._refresh_status_cache()
            return {
                "session_id": self.session_id,
                "seq": req.seq,
                "step": self.step,
                "learning_rate": lr,
                "grad_norm": grad_norm,
                "clipped": clip_coef < 1.0,
                "weights_sha256": self._adapter_sha256(self._lora_a, self._lora_b),
            }

    def snapshot(self, req: SnapshotRequest) -> dict[str, Any]:
        with self._state_lock:
            self._require_valid()
            cloned = self._clone_adapter()
            snap_dir = self.work_dir / "snapshots" / f"seq_{req.seq}"
            digest = self._write_adapter_dir(
                snap_dir, cloned[0], cloned[1], step=self.step, seq=req.seq
            )
            self._snapshots[req.seq] = {
                "adapter": cloned,
                "step": self.step,
                "name": req.name,
                "sha256": digest,
                "adapter_dir": str(snap_dir),
            }
            self._snapshots.move_to_end(req.seq)
            self._evict_snapshots_if_needed()

            sampler_synced = False
            if req.sync_sampler and self._vllm_configured:
                worker = self._require_vllm_alive()
                try:
                    worker.load_lora(f"snapshot:{req.seq}", snap_dir)
                    worker.load_lora("current", snap_dir)
                except (IPCClosedError, IPCError) as exc:
                    raise ProtocolError(
                        f"vLLM sampler worker failed during snapshot sync: {exc}",
                        status_code=503,
                        code="service_unavailable",
                        facts={"session_id": self.session_id},
                    ) from exc
                self.synced_snapshots.add(req.seq)
                self.sampler_synced_step = self.step
                sampler_synced = True
            self._refresh_status_cache()
            return {
                "session_id": self.session_id,
                "seq": req.seq,
                "step": self.step,
                "snapshot_selector": f"snapshot:{req.seq}",
                "name": req.name,
                "sha256": digest,
                "adapter_dir": str(snap_dir),
                "sampler_synced": sampler_synced,
            }

    def save_state(self, req: SaveStateRequest) -> dict[str, Any]:
        with self._state_lock:
            self._require_valid()
            out_dir = _resolve_confined_path(self.work_dir, req.path, field_name="save_state.path")
            out_dir.mkdir(parents=True, exist_ok=True)
            payload: dict[str, Any] = {
                "schema": "actuator.trainer_api.state/v1",
                "session_id": self.session_id,
                "model": self.config.model,
                "backend": "mock",
                "step": self.step,
                "seq": req.seq,
                "lora_a": self._lora_a,
                "lora_b": self._lora_b,
            }
            if req.include_optimizer:
                payload["optimizer"] = {
                    "adam_t": self._adam_t,
                    "m_a": self._m_a,
                    "v_a": self._v_a,
                    "m_b": self._m_b,
                    "v_b": self._v_b,
                }
            state_path = out_dir / "trainer_state.json"
            digest = _atomic_write_json(state_path, payload)
            return {
                "session_id": self.session_id,
                "seq": req.seq,
                "step": self.step,
                "path": str(out_dir),
                "state_file": str(state_path),
                "sha256": digest,
                "include_optimizer": req.include_optimizer,
            }

    def export(self, req: ExportRequest) -> dict[str, Any]:
        with self._state_lock:
            self._require_valid()
            out_dir = _resolve_confined_path(self.work_dir, req.path, field_name="export.path")
            out_dir.mkdir(parents=True, exist_ok=True)
            files: list[str] = []
            if req.format == "adapter":
                cfg_sha = _atomic_write_json(
                    out_dir / "adapter_config.json",
                    {
                        "peft_type": "LORA",
                        "r": self.rank,
                        "lora_alpha": self.config.lora_alpha,
                        "lora_dropout": self.config.lora_dropout,
                        "base_model_name_or_path": self.config.model,
                    },
                )
                w_sha = _atomic_write_json(
                    out_dir / "adapter_weights.json",
                    {
                        "lora_a": self._lora_a,
                        "lora_b": self._lora_b,
                        "step": self.step,
                    },
                )
                files = ["adapter_config.json", "adapter_weights.json"]
                artifact_sha = hashlib.sha256(f"{cfg_sha}:{w_sha}".encode()).hexdigest()
            else:
                # Merged weights W_base + scale * B @ A (non-destructive to active LoRA state).
                merged_w = [
                    [
                        self._w0[v][j]
                        + self.scale
                        * sum(self._lora_b[v][r] * self._lora_a[r][j] for r in range(self.rank))
                        for j in range(self.hidden_dim)
                    ]
                    for v in range(self.vocab_size)
                ]
                artifact_sha = _atomic_write_json(
                    out_dir / "merged_model.json",
                    {
                        "base_model": self.config.model,
                        "step": self.step,
                        "weights": merged_w,
                    },
                )
                files = ["merged_model.json"]
            return {
                "session_id": self.session_id,
                "seq": req.seq,
                "step": self.step,
                "format": req.format,
                "path": str(out_dir),
                "files": files,
                "sha256": artifact_sha,
            }

    def sample(self, req: SampleRequest) -> dict[str, Any]:
        prompts = resolve_sample_prompts(req)
        for p_idx, prompt in enumerate(prompts):
            self._validate_token_ids_in_vocab(
                prompt, field_name=f"prompts[{p_idx}]", vocab_size=self.vocab_size
            )
        if req.stop_token_ids:
            self._validate_token_ids_in_vocab(
                req.stop_token_ids,
                field_name="stop_token_ids",
                vocab_size=self.vocab_size,
            )
        # If a vLLM IPC worker is configured, dispatch strictly to it (NEVER silently fall back!).
        if self._vllm_configured:
            return self._dispatch_vllm_sample(req, prompts)

        # Snapshot immutable view of selected weights under short lock, then sample lock-free.
        with self._state_lock:
            self._require_valid()
            a_ref, b_ref, version = self._resolve_adapter(req.weights)
            lora_a = copy.deepcopy(a_ref) if a_ref is not None else None
            lora_b = copy.deepcopy(b_ref) if b_ref is not None else None

        stop_set = set(req.stop_token_ids)
        completions_out: list[dict[str, Any]] = []
        for p_idx, prompt in enumerate(prompts):
            for sample_idx in range(req.n):
                rng = random.Random(
                    (req.seed + p_idx * 1009 + sample_idx * 37)
                    if req.seed is not None
                    else None
                )
                gen_tokens: list[int] = []
                gen_lps: list[float] = []
                finish = "length"
                prev = prompt[-1]
                for _ in range(req.max_tokens):
                    logits, _, _ = self._token_logits(prev, lora_a, lora_b)
                    if req.temperature <= 0.0:
                        lsm, _ = self._log_softmax(logits)
                        chosen = max(range(self.vocab_size), key=lambda idx: logits[idx])
                        lp = lsm[chosen]
                    else:
                        scaled = [x / req.temperature for x in logits]
                        order = sorted(
                            range(self.vocab_size), key=lambda idx: scaled[idx], reverse=True
                        )
                        if req.top_k > 0:
                            order = order[: min(req.top_k, self.vocab_size)]
                        max_s = scaled[order[0]]
                        exps = [math.exp(scaled[i] - max_s) for i in order]
                        z = sum(exps)
                        probs_ord = [e / z for e in exps]
                        if req.top_p < 1.0:
                            cum = 0.0
                            kept_o: list[int] = []
                            kept_p: list[float] = []
                            for idx_v, p_v in zip(order, probs_ord):
                                kept_o.append(idx_v)
                                kept_p.append(p_v)
                                cum += p_v
                                if cum >= req.top_p:
                                    break
                            order = kept_o
                            norm = sum(kept_p)
                            probs_ord = [p_v / norm for p_v in kept_p]
                        u = rng.random()
                        acc = 0.0
                        chosen = order[-1]
                        chosen_p = probs_ord[-1]
                        for idx_v, p_v in zip(order, probs_ord):
                            acc += p_v
                            if u <= acc:
                                chosen = idx_v
                                chosen_p = p_v
                                break
                        lp = math.log(max(chosen_p, 1e-30))
                    gen_tokens.append(int(chosen))
                    gen_lps.append(float(lp))
                    prev = chosen
                    if chosen in stop_set:
                        finish = "stop"
                        break
                completions_out.append(
                    SampleCompletion.from_tokens(
                        prompt_token_ids=prompt,
                        token_ids=gen_tokens,
                        logprobs_values=gen_lps if req.return_logprobs else None,
                        finish_reason=finish,
                        weights_version=version,
                    ).to_dict()
                )
        return {
            "session_id": self.session_id,
            "weights": req.weights,
            "logprobs_mode": req.logprobs_mode,
            "completions": completions_out,
        }


# ---------------------------------------------------------------------------
# Lazy-Torch Real GPU PEFT LoRA Trainer Session
# ---------------------------------------------------------------------------


class LoraTrainerSession(BaseTrainerSession):
    """Real GPU PyTorch + PEFT LoRA session with lazy imports and atomic rollback.

    ``torch``, ``transformers``, and ``peft`` are imported strictly inside ``_load_model()``
    so importing ``actuator.trainer_api`` never loads PyTorch.
    """

    def __init__(
        self,
        session_id: str,
        config: CreateSessionRequest,
        *,
        work_dir: Path | None = None,
        vllm_client: VllmWorkerClient | None = None,
    ) -> None:
        super().__init__(
            session_id,
            config,
            work_dir=work_dir,
            vllm_client=vllm_client,
            auto_start_vllm=False,
        )
        self._model: Any = None
        self._tokenizer: Any = None
        self._optimizer: Any = None
        self._device: Any = None
        self.vocab_size: int = max(1, int(config.vocab_size))
        try:
            self._load_model()
            self._start_vllm_worker()
        except Exception:
            self.close()
            raise

    def _load_model(self) -> None:
        try:
            import torch
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ActuatorRefusal(
                "LoraTrainerSession requires torch, transformers, and peft "
                f"(install actuator-train[trl]): {exc}",
                code="engine_missing",
                facts={"part": "trl"},
            ) from exc

        torch.manual_seed(int(self.config.seed))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = (
            torch.bfloat16
            if (device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )
        base = AutoModelForCausalLM.from_pretrained(self.config.model, torch_dtype=dtype)
        base.to(device)
        lora_cfg = LoraConfig(
            r=int(self.config.lora_rank),
            lora_alpha=float(self.config.lora_alpha),
            lora_dropout=float(self.config.lora_dropout),
            target_modules=self.config.target_modules or "all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lora_cfg, adapter_name="default")
        # Register immutable frozen initial adapter for zero-copy `weights="initial"`.
        model.add_adapter("__initial__", lora_cfg)
        with torch.no_grad():
            state = model.state_dict()
            for name, param in model.named_parameters():
                if ".__initial__." in name:
                    src_name = name.replace(".__initial__.", ".default.")
                    if src_name in state:
                        param.copy_(state[src_name])
                    param.requires_grad_(False)
        model.set_adapter("default")

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable,
            lr=float(self.config.learning_rate),
            weight_decay=float(self.config.weight_decay),
        )
        self._model = model
        self._tokenizer = AutoTokenizer.from_pretrained(self.config.model)
        self._optimizer = optimizer
        self._device = device
        emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        cfg_vocab = getattr(getattr(model, "config", None), "vocab_size", None)
        emb_vocab = getattr(emb, "num_embeddings", None)
        resolved_vocab = emb_vocab or cfg_vocab or self.config.vocab_size
        self.vocab_size = max(1, int(resolved_vocab))

    def _on_snapshot_evicted(self, snap_seq: int, snap_info: Mapping[str, Any]) -> None:
        adapter_name = snap_info.get("adapter_name")
        if self._model is not None and adapter_name:
            peft_cfg = getattr(self._model, "peft_config", None)
            if isinstance(peft_cfg, Mapping) and adapter_name in peft_cfg:
                self._model.set_adapter("default")
                self._model.delete_adapter(adapter_name)
        super()._on_snapshot_evicted(snap_seq, snap_info)

    def _sync_current_adapter_to_vllm(self) -> int:
        worker = self._require_vllm_alive()
        sync_dir = self.work_dir / "sync" / f"current_step_{self.step}"
        sync_dir.mkdir(parents=True, exist_ok=True)
        self._model.set_adapter("default")
        self._model.save_pretrained(str(sync_dir), selected_adapters=["default"])
        worker.load_lora("current", sync_dir)
        self.sampler_synced_step = self.step
        self._refresh_status_cache()
        return self.step

    def _sync_initial_adapter_to_vllm(self) -> None:
        worker = self._require_vllm_alive()
        init_dir = self.work_dir / "sync" / "initial"
        init_dir.mkdir(parents=True, exist_ok=True)
        self._model.set_adapter("__initial__")
        try:
            self._model.save_pretrained(str(init_dir), selected_adapters=["__initial__"])
        finally:
            self._model.set_adapter("default")
        worker.load_lora("initial", init_dir)
        self._initial_synced_to_vllm = True

    @contextlib.contextmanager
    def _adapter_context(self, weights: str) -> Iterator[str]:
        kind, snap_seq = parse_weight_selector(weights)
        if kind == "current":
            self._model.set_adapter("default")
            yield f"current@step={self.step}"
            return
        if kind == "base":
            with self._model.disable_adapter():
                yield "base"
            self._model.set_adapter("default")
            return
        if kind == "initial":
            self._model.set_adapter("__initial__")
            try:
                yield "initial"
            finally:
                self._model.set_adapter("default")
            return
        assert snap_seq is not None
        snap = self._snapshots.get(snap_seq)
        if snap is None:
            raise SnapshotNotFoundError(
                f"Unknown snapshot selector {weights!r}; available: {sorted(self._snapshots)}.",
                facts={"weights": weights},
            )
        self._snapshots.move_to_end(snap_seq)
        adapter_name = snap["adapter_name"]
        self._model.set_adapter(adapter_name)
        try:
            yield f"snapshot:{snap_seq}@step={snap['step']}"
        finally:
            self._model.set_adapter("default")

    def _compute_logprobs_for_datum(self, datum: Datum) -> Any:
        import torch
        import torch.nn.functional as F

        in_toks, tgt_toks = _datum_pairs(datum)
        inp = torch.tensor([in_toks], dtype=torch.long, device=self._device)
        tgt = torch.tensor(tgt_toks, dtype=torch.long, device=self._device)
        logits = self._model(input_ids=inp).logits[0]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

    def forward(self, req: ForwardRequest) -> dict[str, Any]:
        import torch

        with self._state_lock:
            self._require_valid()
            self._validate_data_token_bounds(req.data, self.vocab_size)
            all_lps: list[list[float]] = []
            loss_inputs: list[LossInputs] = []
            was_training = bool(self._model.training)
            self._model.eval()
            try:
                with torch.no_grad(), self._adapter_context(req.weights) as version:
                    for datum in req.data:
                        lp_t = self._compute_logprobs_for_datum(datum)
                        row = [float(v) for v in lp_t.detach().float().cpu().tolist()]
                        all_lps.append(row)
                        loss_inputs.append(_datum_to_loss_inputs(datum, row))
            finally:
                if was_training:
                    self._model.train()
            loss_val: float | None = None
            metrics: dict[str, float] = {}
            if req.loss is not None:
                res = compute_loss_reference(req.loss, loss_inputs, req.loss_config)
                loss_val = res.loss
                metrics = dict(res.metrics)
            out: dict[str, Any] = {
                "session_id": self.session_id,
                "step": self.step,
                "weights": req.weights,
                "weights_version": version,
                "loss": loss_val,
                "metrics": metrics,
            }
            if req.return_logprobs:
                out["logprobs"] = [encode_tensor(row, dtype="float32").to_dict() for row in all_lps]
            return out

    def forward_backward(self, req: ForwardBackwardRequest) -> dict[str, Any]:
        import torch

        with self._state_lock:
            self._require_valid()
            self._validate_data_token_bounds(req.data, self.vocab_size)
            self._model.set_adapter("default")
            self._model.train()

            # Snapshot pending gradients on CPU so OOM mid-microbatch rolls back atomically.
            trainable = [p for p in self._model.parameters() if p.requires_grad]
            grad_snap = [
                p.grad.detach().cpu().clone() if p.grad is not None else None for p in trainable
            ]
            prev_mb = self.pending_micro_batches
            prev_toks = self.pending_tokens

            batches = _micro_batches_for_loss(req.data, req.micro_batch_size, req.loss)
            mb_weights = _compute_microbatch_weights(req.loss, batches, req.loss_config)
            all_lps: list[list[float]] = []
            weighted_loss = 0.0
            per_mb_metrics: list[dict[str, float]] = []
            tokens_this_call = 0

            try:
                for mb, mb_weight in zip(batches, mb_weights):
                    lp_tensors: list[Any] = []
                    aux_list: list[LossInputs] = []
                    for datum in mb:
                        lp_t = self._compute_logprobs_for_datum(datum)
                        lp_tensors.append(lp_t)
                        row_vals = [float(v) for v in lp_t.detach().float().cpu().tolist()]
                        aux_list.append(_datum_to_loss_inputs(datum, row_vals))
                        all_lps.append(row_vals)
                        tokens_this_call += len(row_vals)

                    loss_t, metrics = compute_loss_torch(
                        req.loss, lp_tensors, aux_list, req.loss_config
                    )
                    eff_scale = float(req.accum_scale) * mb_weight
                    if eff_scale != 0.0:
                        (loss_t * eff_scale).backward()
                    weighted_loss += float(loss_t.detach().float().item()) * mb_weight
                    per_mb_metrics.append(dict(metrics))
                    self.pending_micro_batches += 1
                    self.pending_tokens += sum(len(a.logprobs) for a in aux_list)
            except Exception as exc:
                for p, saved in zip(trainable, grad_snap):
                    if saved is None:
                        p.grad = None
                    else:
                        p.grad = saved.to(device=p.device, dtype=p.dtype)
                self.pending_micro_batches = prev_mb
                self.pending_tokens = prev_toks
                self._refresh_status_cache()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise ActuatorRefusal(
                        "CUDA out of memory during forward_backward; pending gradients were "
                        "atomically restored.",
                        code="out_of_memory",
                        facts={"session_id": self.session_id},
                    ) from exc
                raise

            self._refresh_status_cache()
            merged_metrics = _merge_microbatch_metrics(
                req.loss, per_mb_metrics, mb_weights, weighted_loss
            )
            sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in trainable if p.grad is not None)
            out: dict[str, Any] = {
                "session_id": self.session_id,
                "seq": req.seq,
                "step": self.step,
                "loss": weighted_loss,
                "loss_name": req.loss,
                "metrics": merged_metrics,
                "tokens_processed": tokens_this_call,
                "pending_micro_batches": self.pending_micro_batches,
                "pending_tokens": self.pending_tokens,
                "pending_grad_norm": math.sqrt(sq),
            }
            if req.return_logprobs:
                out["logprobs"] = [encode_tensor(row, dtype="float32").to_dict() for row in all_lps]
            return out

    def optim_step(self, req: OptimStepRequest) -> dict[str, Any]:
        import torch

        with self._state_lock:
            self._require_valid()
            self._model.set_adapter("default")
            if req.learning_rate is not None:
                for group in self._optimizer.param_groups:
                    group["lr"] = float(req.learning_rate)
            if req.weight_decay is not None:
                for group in self._optimizer.param_groups:
                    group["weight_decay"] = float(req.weight_decay)
            max_gn = (
                float(req.max_grad_norm)
                if req.max_grad_norm is not None
                else float(self.config.max_grad_norm)
            )
            trainable = [p for p in self._model.parameters() if p.requires_grad]
            try:
                grad_norm = (
                    float(torch.nn.utils.clip_grad_norm_(trainable, max_gn).item())
                    if max_gn > 0.0
                    else 0.0
                )
                self._optimizer.step()
                self.step += 1
                if req.zero_grad:
                    self._optimizer.zero_grad(set_to_none=True)
                    self.pending_micro_batches = 0
                    self.pending_tokens = 0
            except Exception:
                self._state_valid = False
                self._refresh_status_cache()
                raise
            self._refresh_status_cache()
            return {
                "session_id": self.session_id,
                "seq": req.seq,
                "step": self.step,
                "learning_rate": float(self._optimizer.param_groups[0]["lr"]),
                "grad_norm": grad_norm,
                "clipped": max_gn > 0.0 and grad_norm > max_gn,
            }

    def snapshot(self, req: SnapshotRequest) -> dict[str, Any]:
        import torch

        with self._state_lock:
            self._require_valid()
            snap_name = f"__snap_{req.seq}__"
            snap_dir = self.work_dir / "snapshots" / f"seq_{req.seq}"
            snap_dir.mkdir(parents=True, exist_ok=True)
            self._model.set_adapter("default")
            self._model.save_pretrained(str(snap_dir), selected_adapters=["default"])
            if snap_name not in self._model.peft_config:
                self._model.load_adapter(str(snap_dir), adapter_name=snap_name, is_trainable=False)
            with torch.no_grad():
                for name, p in self._model.named_parameters():
                    if f".{snap_name}." in name:
                        p.requires_grad_(False)
            self._model.set_adapter("default")
            self._snapshots[req.seq] = {
                "adapter_name": snap_name,
                "step": self.step,
                "name": req.name,
                "adapter_dir": str(snap_dir),
            }
            self._snapshots.move_to_end(req.seq)
            self._evict_snapshots_if_needed()

            sampler_synced = False
            if req.sync_sampler and self._vllm_configured:
                worker = self._require_vllm_alive()
                try:
                    worker.load_lora(f"snapshot:{req.seq}", snap_dir)
                    worker.load_lora("current", snap_dir)
                except (IPCClosedError, IPCError) as exc:
                    raise ProtocolError(
                        f"vLLM sampler worker failed during snapshot sync: {exc}",
                        status_code=503,
                        code="service_unavailable",
                        facts={"session_id": self.session_id},
                    ) from exc
                self.synced_snapshots.add(req.seq)
                self.sampler_synced_step = self.step
                sampler_synced = True
            self._refresh_status_cache()
            return {
                "session_id": self.session_id,
                "seq": req.seq,
                "step": self.step,
                "snapshot_selector": f"snapshot:{req.seq}",
                "name": req.name,
                "adapter_dir": str(snap_dir),
                "sampler_synced": sampler_synced,
            }

    def save_state(self, req: SaveStateRequest) -> dict[str, Any]:
        import torch

        with self._state_lock:
            self._require_valid()
            out_dir = _resolve_confined_path(self.work_dir, req.path, field_name="save_state.path")
            out_dir.mkdir(parents=True, exist_ok=True)
            self._model.set_adapter("default")
            self._model.save_pretrained(str(out_dir), selected_adapters=["default"])
            if req.include_optimizer:
                torch.save(self._optimizer.state_dict(), out_dir / "optimizer.pt")
            digest = _atomic_write_json(
                out_dir / "trainer_meta.json",
                {
                    "schema": "actuator.trainer_api.state/v1",
                    "session_id": self.session_id,
                    "model": self.config.model,
                    "step": self.step,
                    "seq": req.seq,
                    "include_optimizer": req.include_optimizer,
                },
            )
            return {
                "session_id": self.session_id,
                "seq": req.seq,
                "step": self.step,
                "path": str(out_dir),
                "sha256": digest,
                "include_optimizer": req.include_optimizer,
            }

    def export(self, req: ExportRequest) -> dict[str, Any]:
        with self._state_lock:
            self._require_valid()
            out_dir = _resolve_confined_path(self.work_dir, req.path, field_name="export.path")
            out_dir.mkdir(parents=True, exist_ok=True)
            self._model.set_adapter("default")
            if req.format == "adapter":
                self._model.save_pretrained(str(out_dir), selected_adapters=["default"])
                if self._tokenizer is not None:
                    self._tokenizer.save_pretrained(str(out_dir))
            else:
                merged = copy.deepcopy(self._model).merge_and_unload()
                merged.save_pretrained(str(out_dir))
                if self._tokenizer is not None:
                    self._tokenizer.save_pretrained(str(out_dir))
                del merged
            files = sorted(p.name for p in out_dir.iterdir() if p.is_file())
            return {
                "session_id": self.session_id,
                "seq": req.seq,
                "step": self.step,
                "format": req.format,
                "path": str(out_dir),
                "files": files,
            }

    def sample(self, req: SampleRequest) -> dict[str, Any]:
        prompts = resolve_sample_prompts(req)
        for p_idx, prompt in enumerate(prompts):
            self._validate_token_ids_in_vocab(
                prompt, field_name=f"prompts[{p_idx}]", vocab_size=self.vocab_size
            )
        if req.stop_token_ids:
            self._validate_token_ids_in_vocab(
                req.stop_token_ids,
                field_name="stop_token_ids",
                vocab_size=self.vocab_size,
            )
        # If a vLLM IPC worker is configured, dispatch strictly to it (NEVER silently fall back!).
        if self._vllm_configured:
            return self._dispatch_vllm_sample(req, prompts)

        import torch
        import torch.nn.functional as F

        with self._state_lock:
            self._require_valid()
            was_training = bool(self._model.training)
            self._model.eval()
            try:
                effective_stop_ids: list[int] = [int(t) for t in req.stop_token_ids]
                if not effective_stop_ids and self._tokenizer is not None:
                    tok_eos = getattr(self._tokenizer, "eos_token_id", None)
                    if isinstance(tok_eos, int):
                        effective_stop_ids = [tok_eos]
                    elif isinstance(tok_eos, (list, tuple)):
                        effective_stop_ids = [int(t) for t in tok_eos if isinstance(t, int)]

                with torch.no_grad(), self._adapter_context(req.weights) as version:
                    completions_out: list[dict[str, Any]] = []
                    for p_idx, prompt in enumerate(prompts):
                        inp = torch.tensor([prompt], dtype=torch.long, device=self._device)
                        do_sample = req.temperature > 0.0
                        gen_kwargs: dict[str, Any] = {
                            "max_new_tokens": req.max_tokens,
                            "do_sample": do_sample,
                            "num_return_sequences": req.n,
                            "return_dict_in_generate": True,
                            "output_scores": req.return_logprobs,
                        }
                        if do_sample:
                            gen_kwargs["temperature"] = req.temperature
                            gen_kwargs["top_p"] = req.top_p
                            # Explicitly map top_k <= 0 (including -1) to 0 so transformers never
                            # falls through to its default top_k=50.
                            gen_kwargs["top_k"] = int(req.top_k) if req.top_k > 0 else 0
                        if effective_stop_ids:
                            gen_kwargs["eos_token_id"] = (
                                effective_stop_ids
                                if len(effective_stop_ids) > 1
                                else effective_stop_ids[0]
                            )

                        if req.seed is not None:
                            devices = (
                                [self._device.index if self._device.index is not None else 0]
                                if getattr(self._device, "type", None) == "cuda"
                                else []
                            )
                            with torch.random.fork_rng(devices=devices):
                                seed_val = int(req.seed) + p_idx * 1009
                                torch.manual_seed(seed_val)
                                if devices and torch.cuda.is_available():
                                    torch.cuda.manual_seed(seed_val)
                                out = self._model.generate(input_ids=inp, **gen_kwargs)
                        else:
                            out = self._model.generate(input_ids=inp, **gen_kwargs)

                        for seq_idx in range(out.sequences.shape[0]):
                            raw_gen_ids = [
                                int(t) for t in out.sequences[seq_idx, len(prompt) :].tolist()
                            ]
                            gen_ids, finish = _trim_generated_tokens(
                                raw_gen_ids, stop_token_ids=effective_stop_ids
                            )
                            lps: list[float] | None = None
                            if req.return_logprobs and out.scores:
                                lps = []
                                for step_i, tok_id in enumerate(gen_ids):
                                    step_scores = out.scores[step_i][seq_idx].float()
                                    step_lsm = F.log_softmax(step_scores, dim=-1)
                                    lps.append(float(step_lsm[tok_id].item()))
                            completions_out.append(
                                SampleCompletion.from_tokens(
                                    prompt_token_ids=prompt,
                                    token_ids=gen_ids,
                                    logprobs_values=lps,
                                    finish_reason=finish,
                                    weights_version=version,
                                ).to_dict()
                            )
                    return {
                        "session_id": self.session_id,
                        "weights": req.weights,
                        "logprobs_mode": req.logprobs_mode,
                        "completions": completions_out,
                    }
            finally:
                if was_training:
                    self._model.train()


def create_trainer_session(
    session_id: str,
    config: CreateSessionRequest,
    *,
    work_dir: Path | None = None,
    vllm_client: VllmWorkerClient | None = None,
) -> BaseTrainerSession:
    """Instantiate the requested trainer backend (``mock`` or lazy-torch ``torch``)."""
    if config.backend == "mock":
        return MockTrainerSession(
            session_id,
            config,
            work_dir=work_dir,
            vllm_client=vllm_client,
        )
    return LoraTrainerSession(
        session_id,
        config,
        work_dir=work_dir,
        vllm_client=vllm_client,
    )

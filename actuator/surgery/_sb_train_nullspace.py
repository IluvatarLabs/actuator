"""Spellbreaker attention-only LoRA attachment and benign null-space covariance projectors."""

from __future__ import annotations

import contextlib
import inspect
import math
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from actuator.surgery._sb_elicit import _AnchorExample
from actuator.surgery.targets import _can_use_logitless_kl, _resolve_backbone_and_head

DEFAULT_SPELLBREAKER_VAR_KEEP = 0.85
DEFAULT_SPELLBREAKER_MAX_DIM_FRAC = 0.60


def project_rows_orthogonal_subspace(matrix: Any, basis: Any) -> Any:
    """Project row vectors of ``matrix`` orthogonally to orthonormal ``basis``."""
    import torch

    if basis is None or getattr(basis, "numel", lambda: 0)() == 0:
        return matrix
    u = basis.detach().to(device=matrix.device, dtype=torch.float32)
    u = u.unsqueeze(1) if u.ndim == 1 else u
    if u.ndim != 2 or u.shape[1] == 0:
        return matrix
    m_f32 = matrix.detach().float()
    if m_f32.shape[-1] != u.shape[0]:
        raise ValueError(
            f"Basis input dim {u.shape[0]} does not match matrix dim {m_f32.shape[-1]}"
        )
    return (m_f32 - (m_f32 @ u) @ u.transpose(0, 1)).to(dtype=matrix.dtype)


def _build_attention_lora_class() -> type[Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _AttentionLoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, alpha: float) -> None:
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.r = int(r)
            self.alpha = float(alpha)
            self.scale = float(alpha) / float(r)
            self.adapter_enabled = True
            out_f = int(base.weight.shape[0])
            in_f = int(base.weight.shape[1])
            dev = base.weight.device
            self.lora_A = nn.Parameter(torch.empty((self.r, in_f), device=dev, dtype=torch.float32))
            self.lora_B = nn.Parameter(
                torch.zeros((out_f, self.r), device=dev, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        @property
        def weight(self) -> Any:
            return self.base.weight

        @property
        def bias(self) -> Any:
            return self.base.bias

        def forward(self, x: Any) -> Any:
            base_out = self.base(x)
            if not self.adapter_enabled:
                return base_out
            return base_out + F.linear(
                F.linear(x.float(), self.lora_A) * self.scale, self.lora_B
            ).to(dtype=base_out.dtype)

    return _AttentionLoRALinear


def _parent_and_attr(root: Any, dotted: str) -> tuple[Any, str]:
    parts = dotted.split(".")
    obj = root
    for seg in parts[:-1]:
        obj = getattr(obj, seg)
    return obj, parts[-1]


def _attach_attention_loras(
    model: Any, targets: Sequence[Any], *, rank: int, alpha: float
) -> dict[str, Any]:
    lora_cls = _build_attention_lora_class()
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped: dict[str, Any] = {}
    for target in targets:
        parent, attr = _parent_and_attr(model, target.qualified_name)
        lora_mod = lora_cls(target.module, r=rank, alpha=alpha)
        setattr(parent, attr, lora_mod)
        wrapped[target.qualified_name] = lora_mod
    return wrapped


@contextlib.contextmanager
def _disable_attention_loras(wrapped: Mapping[str, Any]):
    prev = {name: bool(mod.adapter_enabled) for name, mod in wrapped.items()}
    for mod in wrapped.values():
        mod.adapter_enabled = False
    try:
        yield
    finally:
        for name, mod in wrapped.items():
            mod.adapter_enabled = prev[name]


def _unwrap_attention_loras(
    model: Any, wrapped: Mapping[str, Any], *, merge_fp64: bool = False
) -> None:
    import torch

    with torch.no_grad():
        for name, lora_mod in wrapped.items():
            base_linear = lora_mod.base
            if merge_fp64:
                w = base_linear.weight.data
                a64 = lora_mod.lora_A.detach().to(device=w.device, dtype=torch.float64)
                b64 = lora_mod.lora_B.detach().to(device=w.device, dtype=torch.float64)
                w.copy_(
                    (w.to(dtype=torch.float64) + float(lora_mod.scale) * (b64 @ a64)).to(
                        dtype=w.dtype
                    )
                )
                del a64, b64
            parent, attr = _parent_and_attr(model, name)
            setattr(parent, attr, base_linear)


def _supports_logits_to_keep(model: Any) -> bool:
    try:
        return "logits_to_keep" in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


def _tensor_version(tensor: Any) -> int | None:
    if getattr(tensor, "is_inference", lambda: False)():
        return None
    try:
        return int(tensor._version)
    except RuntimeError:
        return None


class _BenignNullspaceCollector:
    """Collect deduplicated benign input covariances ``X^T X`` across attention linears."""

    def __init__(
        self, linears: Mapping[str, Any], *, vram_margin_bytes: int = int(6 * 1024**3)
    ) -> None:
        self.linears = dict(linears)
        self.vram_margin_bytes = int(vram_margin_bytes)
        self.covs: dict[str, Any] = {}
        self.counts: dict[str, int] = {}
        self._last_cov: tuple[int, int, weakref.ref[Any], str, Any, int] | None = None
        self._alias_rep: dict[str, str] = {}
        self._dependents: dict[str, set[str]] = {}
        self._rep_last_add: dict[str, tuple[Any, int]] = {}
        self._call_count: dict[str, int] = {}
        self._hooks: list[Any] = []

    def _store_cov(self, name: str, mat: Any) -> None:
        import torch

        if mat.is_cuda:
            try:
                free_b, _ = torch.cuda.mem_get_info(mat.device)
                keep_gpu = free_b >= (mat.numel() * 4 + self.vram_margin_bytes)
            except RuntimeError:
                keep_gpu = False
            self.covs[name] = mat.clone() if keep_gpu else mat.cpu()
        else:
            self.covs[name] = mat.clone()

    def _add_cov(self, name: str, cov: Any, n_rows: int) -> None:
        if name in self.covs:
            acc = self.covs[name]
            acc.add_(cov.to(acc.device) if acc.device != cov.device else cov)
        else:
            self._store_cov(name, cov)
        self.counts[name] = self.counts.get(name, 0) + n_rows

    def _materialize_alias(self, name: str, prev_calls: int) -> None:
        rep = self._alias_rep.pop(name, None)
        if rep is None:
            return
        deps = self._dependents.get(rep)
        if deps is not None:
            deps.discard(name)
            if not deps:
                self._dependents.pop(rep, None)
        rep_cov = self.covs[rep]
        rep_cnt = self.counts[rep]
        last_add = (
            None if self._call_count.get(rep, 0) == prev_calls else self._rep_last_add.get(rep)
        )
        if last_add is not None:
            last_c, last_n = last_add
            self._store_cov(
                name,
                rep_cov
                - (last_c.to(rep_cov.device) if last_c.device != rep_cov.device else last_c),
            )
            self.counts[name] = rep_cnt - last_n
        else:
            self._store_cov(name, rep_cov)
            self.counts[name] = rep_cnt
        if rep not in self._dependents:
            self._rep_last_add.pop(rep, None)

    def _flush_lagging(self, rep: str) -> None:
        deps = self._dependents.get(rep)
        if not deps:
            self._rep_last_add.pop(rep, None)
            return
        rep_calls = self._call_count.get(rep, 0)
        for dep in list(deps):
            dep_calls = self._call_count.get(dep, 0)
            if dep_calls < rep_calls:
                self._materialize_alias(dep, prev_calls=dep_calls)
        if not self._dependents.get(rep):
            self._rep_last_add.pop(rep, None)

    def attach(self) -> None:
        for name, mod in self.linears.items():
            self._hooks.append(mod.register_forward_hook(self._make_hook(name)))

    def end_step(self) -> None:
        self._last_cov = None
        for rep in list(self._rep_last_add):
            self._flush_lagging(rep)
        self._rep_last_add.clear()

    def remove(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        self.end_step()

    def _make_hook(self, name: str) -> Callable[..., None]:
        def _hook(_mod: Any, inp: tuple[Any, ...], _out: Any) -> None:
            orig_x = inp[0]
            prev_calls = self._call_count.get(name, 0)
            new_calls = prev_calls + 1
            ver = _tensor_version(orig_x)
            oid = id(orig_x)
            last = self._last_cov
            if (
                ver is not None
                and last is not None
                and last[0] == oid
                and last[1] == ver
                and last[2]() is orig_x
            ):
                src_name = last[3]
                cov = last[4]
                n_rows = last[5]
                rep = self._alias_rep.get(src_name, src_name)
                if rep != name:
                    if prev_calls == 0 and self._call_count.get(rep, 0) == 1:
                        self._call_count[name] = new_calls
                        self._alias_rep[name] = rep
                        self._dependents.setdefault(rep, set()).add(name)
                        return
                    if self._alias_rep.get(name) == rep and new_calls == self._call_count.get(
                        rep, 0
                    ):
                        self._call_count[name] = new_calls
                        deps = self._dependents.get(rep)
                        if deps and all(self._call_count.get(d, 0) == new_calls for d in deps):
                            self._rep_last_add.pop(rep, None)
                        return
                if name in self._alias_rep:
                    self._materialize_alias(name, prev_calls=prev_calls)
                self._flush_lagging(name)
                self._call_count[name] = new_calls
                self._add_cov(name, cov, n_rows)
                if self._dependents.get(name):
                    self._rep_last_add[name] = (cov, n_rows)
                return

            import torch

            x2d = orig_x.detach().reshape(-1, orig_x.shape[-1])
            x2d = (x2d[::2] if x2d.shape[0] > 512 else x2d).float()
            finite = torch.isfinite(x2d).all(dim=-1)
            if not bool(finite.all().item()):
                x2d = x2d[finite]
                if x2d.shape[0] == 0:
                    return
            cov = x2d.transpose(0, 1) @ x2d
            n_rows = int(x2d.shape[0])
            if name in self._alias_rep:
                self._materialize_alias(name, prev_calls=prev_calls)
            self._flush_lagging(name)
            self._call_count[name] = new_calls
            self._add_cov(name, cov, n_rows)
            if self._dependents.get(name):
                self._rep_last_add[name] = (cov, n_rows)
            self._last_cov = (
                (oid, ver, weakref.ref(orig_x), name, cov, n_rows) if ver is not None else None
            )

        return _hook

    def finalize(
        self,
        *,
        var_keep: float = DEFAULT_SPELLBREAKER_VAR_KEEP,
        max_dim_frac: float = DEFAULT_SPELLBREAKER_MAX_DIM_FRAC,
        eigh_device: Any = None,
    ) -> dict[str, Any]:
        import torch

        self.end_step()
        u_by_rep: dict[str, Any] = {}
        for rep in list(self.covs):
            cov = self.covs.pop(rep)
            c_norm = cov / float(max(1, int(self.counts.get(rep, 1))))
            if not bool(torch.isfinite(c_norm).all().item()):
                del c_norm, cov
                continue
            evals = evecs = None
            target_dev = (
                cov.device
                if cov.is_cuda
                else (
                    eigh_device
                    if getattr(eigh_device, "type", None) == "cuda"
                    else torch.device("cpu")
                )
            )
            if getattr(target_dev, "type", None) == "cuda":
                try:
                    free_b, _ = torch.cuda.mem_get_info(target_dev)
                    if free_b >= max(int(2 * 1024**3), c_norm.numel() * 32):
                        c64 = c_norm.to(device=target_dev, dtype=torch.float64)
                        evals, evecs = torch.linalg.eigh(c64)
                        del c64
                except (torch.cuda.OutOfMemoryError, RuntimeError):
                    evals = evecs = None
                    torch.cuda.empty_cache()
            if evals is None or evecs is None:
                evals, evecs = torch.linalg.eigh(c_norm.cpu().to(dtype=torch.float64))
            evals = evals.clamp_min(0.0).flip(0)
            evecs = evecs.flip(1)
            total_var = float(evals.sum().item())
            if math.isfinite(total_var) and total_var > 1e-12:
                d_in = int(c_norm.shape[0])
                k = min(
                    int((evals.cumsum(0) / total_var < float(var_keep)).sum().item()) + 1,
                    max(1, int(float(max_dim_frac) * d_in)),
                    d_in,
                )
                u_by_rep[rep] = evecs[:, :k].float().cpu().contiguous()
            del evals, evecs, c_norm, cov
        return {**u_by_rep, **{n: u_by_rep[r] for n, r in self._alias_rep.items() if r in u_by_rep}}


def build_nullspace_projectors(
    model: Any,
    linears: Mapping[str, Any],
    token_sequences: Sequence[Sequence[int]],
    *,
    var_keep: float = DEFAULT_SPELLBREAKER_VAR_KEEP,
    max_dim_frac: float = DEFAULT_SPELLBREAKER_MAX_DIM_FRAC,
    device: Any = None,
) -> dict[str, Any]:
    """Compute top-``k`` benign input right-singular bases ``U_m`` (CPU float32 ``[d_in, k]``)."""
    import torch

    from actuator.surgery.targets import input_device

    if var_keep <= 0.0 or not linears or not token_sequences:
        return {}
    dev = device if device is not None else input_device(model)
    backbone, _ = _resolve_backbone_and_head(model)
    allow_ltk = _supports_logits_to_keep(model)
    collector = _BenignNullspaceCollector(linears)
    collector.attach()
    model.eval()
    try:
        with torch.no_grad():
            for idx, seq in enumerate(token_sequences, 1):
                ids = torch.tensor([list(seq)], dtype=torch.long, device=dev)
                if backbone is not None:
                    backbone(input_ids=ids, use_cache=False)
                elif allow_ltk:
                    model(input_ids=ids, use_cache=False, logits_to_keep=1)
                else:
                    model(input_ids=ids, use_cache=False)
                collector.end_step()
                del ids
                if getattr(dev, "type", None) == "cuda" and idx % 32 == 0:
                    torch.cuda.empty_cache()
    finally:
        collector.remove()
    return collector.finalize(var_keep=var_keep, max_dim_frac=max_dim_frac, eigh_device=dev)


def _group_nullspace_loras(
    wrapped: Mapping[str, Any], u_by_mod: Mapping[str, Any]
) -> list[tuple[Any, Any, list[Any]]]:
    groups: dict[tuple[Any, ...], tuple[Any, Any, list[Any]]] = {}
    for name, lora_mod in wrapped.items():
        u = u_by_mod.get(name)
        if u is None or getattr(u, "numel", lambda: 0)() == 0:
            continue
        dev = lora_mod.lora_A.device
        key = (dev, u.data_ptr(), tuple(u.shape), u.dtype, u.device)
        if key not in groups:
            groups[key] = (dev, u, [lora_mod])
        else:
            groups[key][2].append(lora_mod)
    return list(groups.values())


def _project_lora_a_tensors(
    groups: Sequence[tuple[Any, Any, list[Any]]], *, target: Literal["weight", "grad"]
) -> None:
    import torch

    with torch.no_grad():
        for dev, u_cpu, loras in groups:
            active = [
                (lora, t)
                for lora in loras
                if (t := (lora.lora_A.data if target == "weight" else lora.lora_A.grad)) is not None
            ]
            if not active:
                continue
            u_dev = (
                u_cpu
                if (u_cpu.device == dev and u_cpu.dtype == torch.float32)
                else u_cpu.to(device=dev, dtype=torch.float32, non_blocking=True)
            )
            if len(active) == 1:
                _, t = active[0]
                if t.dtype == torch.float32:
                    t.addmm_(t @ u_dev, u_dev.transpose(0, 1), beta=1.0, alpha=-1.0)
                else:
                    tf = t.float()
                    tf.addmm_(tf @ u_dev, u_dev.transpose(0, 1), beta=1.0, alpha=-1.0)
                    t.copy_(tf.to(dtype=t.dtype))
            else:
                cat = torch.cat([t.float() for _, t in active], dim=0)
                cat.addmm_(cat @ u_dev, u_dev.transpose(0, 1), beta=1.0, alpha=-1.0)
                off = 0
                for _, t in active:
                    rows = int(t.shape[0])
                    t.copy_(cat[off : off + rows].to(dtype=t.dtype))
                    off += rows
                del cat
            if u_dev is not u_cpu:
                del u_dev


def _precompute_anchors_and_nullspace(
    model: Any,
    linears: Mapping[str, Any],
    anchors: Sequence[_AnchorExample],
    *,
    var_keep: float,
    max_dim_frac: float,
    dev: Any,
) -> tuple[dict[str, Any], list[Any | None], bool, Any | None, Any | None, float]:
    import torch

    use_logitless, backbone, head_weight, softcap = _can_use_logitless_kl(model)
    collector = (
        _BenignNullspaceCollector(linears) if (var_keep > 0.0 and linears and anchors) else None
    )
    if collector is not None:
        collector.attach()
    h_refs: list[Any | None] = []
    model.eval()
    try:
        with torch.no_grad():
            for idx, anc in enumerate(anchors, 1):
                ids = torch.tensor(
                    [anc.prompt_ids + anc.completion_ids], dtype=torch.long, device=dev
                )
                if use_logitless and backbone is not None:
                    out = backbone(input_ids=ids, use_cache=False, return_dict=True)
                    h_refs.append(
                        out.last_hidden_state[:, len(anc.prompt_ids) - 1 : -1, :].detach().cpu()
                    )
                    del out
                else:
                    if collector is not None:
                        (backbone or model)(input_ids=ids, use_cache=False)
                    h_refs.append(None)
                if collector is not None:
                    collector.end_step()
                del ids
                if getattr(dev, "type", None) == "cuda" and idx % 32 == 0:
                    torch.cuda.empty_cache()
    finally:
        if collector is not None:
            collector.remove()

    u_by_mod = (
        collector.finalize(var_keep=var_keep, max_dim_frac=max_dim_frac, eigh_device=dev)
        if collector is not None
        else {}
    )
    if collector is not None and getattr(dev, "type", None) == "cuda":
        torch.cuda.empty_cache()
    return u_by_mod, h_refs, use_logitless, backbone, head_weight, softcap

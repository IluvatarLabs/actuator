"""Dynamic GGUF plans: a type per tensor that fits a VRAM budget or stays under a divergence limit.

``Planner`` holds what one model's plans share: tensor sizes, KV cache, RAM. Its two allocators are
water-filling, which spends each byte where it lowers the expected error most, and a ladder of
hand-tuned tiers. A plan is an ``AllocationMask``, saved as ``allocation-mask.json``.
"""

from __future__ import annotations

import functools
import hashlib
import heapq
import json
import math
import re
import struct
import subprocess
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, ValidationError

from actuator.compress._gguf_io import (
    GGML_TYPE_BY_NAME,
    GGMLTypeSpec,
    GGUFHeader,
    align_up,
    kv_get,
    read_gguf_header,
    tensor_nbytes,
)
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json
from actuator.runtime._llama_server_offload import (
    _estimate_gguf_kv_cache_bytes_by_layer,
    _int_at,
    _normalize_gguf_kv,
    _scan_gguf_header_layout,
)

ALLOCATION_SCHEMA = "actuator.allocation/v1"
K_PRESETS = ("q2_k", "q3_k_s", "q3_k_m", "q3_k_l", "q4_k_s", "q4_k_m", "q5_k_s", "q5_k_m")
PRESETS = (*K_PRESETS, "q6_k", "q8_0")
IMATRIX_PRESETS = ("iq2_xs", "iq2_s", "iq2_m")
K_RUNGS = ("q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0")
IMATRIX_RUNGS = ("iq2_xs", "q2_k", "iq3_s", "q4_k", "q5_k", "q6_k", "q8_0")
PROTECTED_RUNGS = K_RUNGS[K_RUNGS.index("q4_k") :]
PROTECTED_ROLES = frozenset({"token_embd", "output", "moe_router", "shared_expert", "edge_layer"})
SOLO_TIERS = ("q3_k_m",)
_NEEDS_IMATRIX = frozenset({"iq3_xxs", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_m", "iq1_s"})
_NO_IMATRIX = frozenset({"token_embd.weight", "per_layer_token_embd.weight", "output.weight"})
_GIB = 1024**3
_VRAM_RESERVE = _GIB // 2
_RAM_RESERVE = 2 * _GIB
_KLD_PASSES = 4
_DATA_DIR = Path(__file__).resolve().parent / "data"
_SIZE_RULES = json.loads((_DATA_DIR / "gguf_size_rules.json").read_text("utf-8"))
_MIXTURES: dict[str, str] = _SIZE_RULES["mixtures"]
_FALLBACK: dict[str, str] = _SIZE_RULES["fallback"]
_UNIFORM = frozenset({"q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "f16", "bf16", "f32"})
_FLOATS = frozenset({"f32", "f16", "bf16"})
_ROLES = tuple((re.compile(p), t, s) for p, t, s in _SIZE_RULES["dynamic_roles"])
_LAYER = re.compile(r"(?:^|\.)blk\.(\d+)\.")
_ROUTED = re.compile(r"^blk\.(\d+)\.(?:.*_exps\.|ffn_(?:gate|up|down|gate_up)\.\d+\.weight$)")
_LISTED = re.compile(
    r"^\[\s*\d+/\s*\d+\]\s+(\S+)\s+-\s+\[[^\]]*\],\s+type\s+=\s+(\S+),"
    r"\s+size\s+=\s+[\d.]+\s+MiB(?:\s+->\s+[\d.]+\s+MiB\s+\(([^)\s]+)\))?"
)
_LISTED_SIZE = re.compile(r"(?:quant|model)\s+size\s*=\s*([\d.]+)\s*([KMG]i?B|B)\b", re.I)
_SIZE = re.compile(r"\s*(\d+(?:\.\d+)?)\s*(?:([kmgt])(?:i?b)?|b|bytes?)?\s*", re.I)


def parse_byte_size(spec: str | int | float) -> int:
    """``24GiB``, ``24GB``, ``24g`` (all 1024-based) or a number of bytes."""
    found = None if isinstance(spec, bool) else _SIZE.fullmatch(str(spec))
    size = round(float(found[1]) * 1024 ** " kmgt".index((found[2] or " ").lower())) if found else 0
    if size <= 0:
        raise ActuatorRefusal(f"cannot parse byte size {spec!r}.", code="refused")
    return size


def _block(kind: str) -> GGMLTypeSpec | None:
    return GGML_TYPE_BY_NAME.get(_MIXTURES.get(kind, kind))


def tensor_type(kind: str) -> str:
    """The ggml tensor type a type or mixture name stands for."""
    block = _block(kind.strip().lower())
    if block is None:
        raise ActuatorRefusal(f"unknown GGUF tensor type {kind!r}.", code="refused")
    return block.name


def _known_type(kind: str) -> str:
    if _block(kind.lower()) is None:
        raise ValueError(f"unknown quantization type {kind!r}")
    return kind.lower()


QuantType = Annotated[str, AfterValidator(_known_type)]


class AllocationMask(BaseModel):
    """One plan. ``tensor_types`` is every tensor's type; the overrides are those we chose."""

    schema_name: Literal["actuator.allocation/v1"] = Field(alias="schema")
    target_vram_bytes: int
    context_length: int
    kv_quant: str
    estimated_kv_bytes: int
    estimated_file_bytes: int
    estimated_total_vram_bytes: int
    calibration_mode: str
    alloc_mode: str
    base_quant: QuantType
    source_sha256: str | None = None
    tensor_types: dict[str, QuantType]
    tensor_type_overrides: dict[str, QuantType]
    role_summary: dict[str, dict[str, int]]
    measured_kld: float | None = None
    layout_sha256: str | None = None
    selection: dict[str, Any] | None = None
    kv_quant_v: str | None = None
    cpu_moe_layers: int = 0

    def as_dict(self) -> dict[str, Any]:
        optional = ("layout_sha256", "selection", "kv_quant_v", "cpu_moe_layers")
        return self.model_dump(by_alias=True, exclude={k for k in optional if not getattr(self, k)})

    def save(self, path: Path) -> Path:
        return atomic_write_json(path, self.as_dict(), sort_keys=True, mode=0o644)

    def overrides(self) -> dict[str, str]:
        """What llama-quantize has to be told, beyond ``base_quant``, to build this plan."""
        base = tensor_type(self.base_quant)
        chosen = {n: tensor_type(k) for n, k in self.tensor_type_overrides.items()}
        if self.base_quant in _UNIFORM:
            return {n: k for n, k in chosen.items() if k != base}
        for name, kind in self.tensor_types.items():
            listed = tensor_type(kind)
            if listed not in _FLOATS and _role(name)[1] != "norm_or_fixed":
                chosen.setdefault(name, listed)
        return chosen


def load_allocation_mask(path: str | Path) -> AllocationMask:
    source = Path(path)
    if not source.is_file():
        raise ActuatorRefusal(f"Allocation mask file does not exist: {source}.")
    try:
        return AllocationMask.model_validate_json(source.read_bytes())
    except (OSError, ValidationError) as exc:
        raise ActuatorRefusal(
            f"Invalid or incomplete allocation mask ({ALLOCATION_SCHEMA}) in {source}: {exc}."
        ) from exc


def layout_sha256(hdr: GGUFHeader) -> str:
    arch = str(kv_get(hdr, "general.architecture") or "unknown")
    shapes = sorted([t.name, list(t.dims)] for t in hdr.tensors)
    body = json.dumps([arch, shapes], separators=(",", ":"))
    return "layout-sha256:" + hashlib.sha256(body.encode()).hexdigest()


def _role(name: str) -> tuple[str, str]:
    return next((tier, summary) for rule, tier, summary in _ROLES if rule.search(name))


def _fitting_type(columns: int, kind: str) -> str:
    wanted = tensor_type(kind)
    options = (wanted, _FALLBACK.get(wanted, "f16"))
    return next((q for q in options if columns % GGML_TYPE_BY_NAME[q].block_size == 0), "f16")


def _bits(columns: int, kind: str) -> float:
    block = GGML_TYPE_BY_NAME[_fitting_type(columns, kind)]
    return block.block_bytes * 8.0 / block.block_size


def read_imatrix_names(path: Path) -> frozenset[str]:
    """The tensors an importance matrix covers, in the GGUF format or the older .dat one."""
    if not path.is_file():
        raise ActuatorRefusal(f"Importance matrix not found: {path}.")
    try:
        names = [t.name for t in read_gguf_header(path).tensors]
        return frozenset(n.removesuffix(".in_sum2") for n in names if n.endswith(".in_sum2"))
    except ActuatorRefusal:
        found = []
        with path.open("rb") as fh:
            (count,) = struct.unpack("<i", fh.read(4))
            for _ in range(count):
                (length,) = struct.unpack("<i", fh.read(4))
                found.append(fh.read(length).decode("utf-8", "replace"))
                (_, values) = struct.unpack("<ii", fh.read(8))
                fh.seek(4 * values, 1)
        return frozenset(found)


def tensor_type_flags(overrides: Mapping[str, str], folder: Path) -> list[str]:
    if not overrides:
        return []
    file = folder / "tensor_types.txt"
    lines = [f"^{re.escape(n)}$={tensor_type(k)}\n" for n, k in overrides.items()]
    file.write_text("".join(lines), encoding="utf-8")
    return ["--tensor-type-file", str(file.absolute())]


@dataclass(frozen=True)
class Quantizer:
    """Asks llama-quantize what it would do with ``base``, without writing a model."""

    binary: Path
    base: Path
    imatrix: Path | None

    def _listing(self, kind: str, overrides: Mapping[str, str]) -> str | None:
        with tempfile.TemporaryDirectory(prefix=".actuator-dryrun-") as folder:
            matrix = ["--imatrix", str(self.imatrix.absolute())] if self.imatrix else []
            flags = [*matrix, *tensor_type_flags(overrides, Path(folder)), "--dry-run"]
            cmd = [str(self.binary.absolute()), *flags, str(self.base.absolute()), kind.upper()]
            done = subprocess.run(cmd, capture_output=True, text=True, errors="replace", cwd=folder)
        return f"{done.stdout}\n{done.stderr}" if done.returncode == 0 else None

    def types(self, kind: str, names: Sequence[str]) -> dict[str, str]:
        lines = (self._listing(kind, {}) or "").splitlines()
        rows = [m for m in (_LISTED.match(line.strip()) for line in lines) if m]
        listed = {row[1]: (row[3] or row[2]).lower() for row in rows}
        if any(_block(listed.get(n, "")) is None for n in names):
            raise ActuatorRefusal(
                f"llama-quantize --dry-run {kind.upper()} failed or omitted tensors."
            )
        return {name: listed[name] for name in names}

    def size(self, mask: AllocationMask) -> int | None:
        found = _LISTED_SIZE.findall(self._listing(mask.base_quant, mask.overrides()) or "")
        return parse_byte_size("".join(found[-1])) if found else None


@dataclass(frozen=True)
class Tier:
    name: str
    base_type: str
    requires_imatrix: bool
    role_types: Mapping[str, str]
    edge_attn_type: str
    edge_mlp_type: str

    def wants(self, role: str, *, edge: bool, routed: bool) -> str:
        if edge and role in ("attn_v_or_o", "attn_qk"):
            return self.edge_attn_type
        if edge and not routed and role in ("mlp_down", "mlp_gate_up"):
            return self.edge_mlp_type
        return self.role_types.get(role, self.role_types["other"])


TIERS = tuple(
    Tier(**row) for row in json.loads((_DATA_DIR / "dynamic_tiers.json").read_text("utf-8"))
)


@dataclass(frozen=True)
class Rung:
    kind: str
    nbytes: int
    error: float


Frontiers = Mapping[str, Sequence[Rung]]


def _convex(points: Sequence[Rung]) -> list[Rung]:
    hull: list[Rung] = []
    for new in sorted(points, key=lambda r: (r.nbytes, r.error)):
        if hull and new.error >= hull[-1].error:
            continue
        while len(hull) > 1:
            a, b = hull[-2:]
            lhs = (a.error - b.error) * (new.nbytes - b.nbytes)
            if lhs > (b.error - new.error) * (b.nbytes - a.nbytes):
                break
            hull.pop()
        hull.append(new)
    return hull


def _water_fill(
    frontiers: Frontiers, budget: int, first: Mapping[str, float]
) -> dict[str, str] | None:
    level = dict.fromkeys(frontiers, 0)
    left = budget - sum(rungs[0].nbytes for rungs in frontiers.values())
    if left < 0:
        return None

    def step(name: str) -> tuple[float, float, str]:
        now, then = frontiers[name][level[name] : level[name] + 2]
        gain = (now.error - then.error) / (then.nbytes - now.nbytes)
        return (-float(f"{gain:.9g}"), -first.get(name, 0.0), name)

    steps = [step(n) for n, rungs in frontiers.items() if len(rungs) > 1]
    heapq.heapify(steps)
    while steps:
        name = heapq.heappop(steps)[2]
        now, then = frontiers[name][level[name] : level[name] + 2]
        if then.nbytes - now.nbytes <= left:
            left -= then.nbytes - now.nbytes
            level[name] += 1
            if level[name] + 1 < len(frontiers[name]):
                heapq.heappush(steps, step(name))
    return {name: frontiers[name][at].kind for name, at in level.items()}


def _kv_cache_bytes(path: Path, context: int, keys: str, values: str) -> int:
    layout = _scan_gguf_header_layout([path])
    k_by = _estimate_gguf_kv_cache_bytes_by_layer(
        layout, context=context, parallel=1, kv_quant=keys
    )
    if values == keys:
        return sum(k_by.values())
    v_by = _estimate_gguf_kv_cache_bytes_by_layer(
        layout, context=context, parallel=1, kv_quant=values
    )
    total = 0.0
    for layer, size in k_by.items():
        key = _int_at(layout.key_length, layer, 1) or 1
        share = key / (key + (_int_at(layout.value_length, layer, key) or key))
        total += size * share + v_by[layer] * (1.0 - share)
    return math.ceil(total)


@dataclass
class Planner:
    """Plans for one 16-bit GGUF. ``presets`` maps each llama.cpp mixture to its tensors' types."""

    hdr: GGUFHeader
    presets: Mapping[str, Mapping[str, str]]
    quantizer: Quantizer
    context: int = 4096
    kv_quant: str = "f16"
    kv_quant_v: str | None = None
    cpu_moe: int | str | None = None
    ram_bytes: int | None = None
    calibration_mode: str = "full"
    alloc_mode: str = "imatrix"
    source_sha256: str | None = None
    weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        auto = isinstance(self.cpu_moe, str) and self.cpu_moe.strip().lower() == "auto"
        whole = isinstance(self.cpu_moe, int) and not isinstance(self.cpu_moe, bool)
        if self.cpu_moe is not None and not auto and not (whole and self.cpu_moe >= 0):
            raise ActuatorRefusal(f"invalid --cpu-moe value {self.cpu_moe!r}.")
        self.kv_quant = _normalize_gguf_kv(self.kv_quant) or "f16"
        self.kv_quant_v = _normalize_gguf_kv(self.kv_quant_v)
        self.kv_bytes = _kv_cache_bytes(
            self.hdr.path, self.context, self.kv_quant, self.kv_quant_v or self.kv_quant
        )
        layers = [int(m[1]) for m in (_LAYER.search(t.name) for t in self.hdr.tensors) if m]
        blocks = kv_get(self.hdr, f"{kv_get(self.hdr, 'general.architecture')}.block_count")
        self.n_layers = _int_at(blocks, 0, 0) or max(layers, default=-1) + 1
        first = next(iter(self.presets.values()))
        self.fixed = {
            t.name: first[t.name]
            for t in self.hdr.tensors
            if all(GGML_TYPE_BY_NAME[p[t.name]].block_size == 1 for p in self.presets.values())
        }
        self.free = [t.name for t in self.hdr.tensors if t.name not in self.fixed]
        self.fixed_bytes = sum(self.nbytes(n, k) for n, k in self.fixed.items())
        ram = self.ram_bytes
        self.spare_ram = (
            math.inf if ram is None else max(0, ram - max(_RAM_RESERVE, int(ram * 0.2)))
        )

    @functools.cached_property
    def _imatrix_names(self) -> frozenset[str]:
        return read_imatrix_names(self.quantizer.imatrix) if self.quantizer.imatrix else frozenset()

    @classmethod
    def of(cls, quantizer: Quantizer, **options: Any) -> Planner:
        hdr = read_gguf_header(quantizer.base)
        names = [t.name for t in hdr.tensors]
        kinds = (*PRESETS, *(IMATRIX_PRESETS if quantizer.imatrix else ()))
        return cls(hdr, {k: quantizer.types(k, names) for k in kinds}, quantizer, **options)

    def nbytes(self, name: str, kind: str) -> int:
        dims = self.hdr.tensor_map[name].dims
        size = tensor_nbytes(dims, _fitting_type(int(dims[0]), kind)) if dims and dims[0] else 0
        return align_up(size, max(self.hdr.alignment, 1))

    def _edge(self, name: str) -> bool:
        found = _LAYER.search(name)
        return found is not None and int(found[1]) in (0, self.n_layers - 1)

    def role(self, name: str) -> str:
        if len(self.hdr.tensor_map[name].dims) <= 1:
            return "norm_or_fixed"
        role = _role(name)[1]
        if role not in PROTECTED_ROLES and role != "norm_or_fixed" and self._edge(name):
            return "edge_layer"
        return role

    @functools.cached_property
    def frontiers(self) -> dict[str, list[Rung]]:
        frontiers = {}
        for name in self.free:
            dims = self.hdr.tensor_map[name].dims
            cols = int(dims[0])
            scale = max(self.weights.get(name, 1.0), 1e-30) * math.prod(dims)
            if self.role(name) in PROTECTED_ROLES:
                rungs = PROTECTED_RUNGS
            else:
                rungs = IMATRIX_RUNGS if name in self._imatrix_names else K_RUNGS
            kinds = (_fitting_type(cols, k) for k in rungs)
            frontiers[name] = _convex(
                [Rung(q, self.nbytes(name, q), scale * 4.0 ** -_bits(cols, q)) for q in kinds]
            )
        return frontiers

    @functools.cached_property
    def _priority(self) -> dict[str, float]:
        return {
            n: sum(_bits(int(self.hdr.tensor_map[n].dims[0]), p[n]) for p in self.presets.values())
            for n in self.free
        }

    def sensitivity_probes(self) -> dict[tuple[str, str], dict[str, str]]:
        bands = min(4, max(1, self.n_layers))
        groups: dict[str, list[str]] = defaultdict(list)
        for t in self.hdr.tensors:
            role = self.role(t.name)
            if role == "norm_or_fixed":
                continue
            layer = _LAYER.search(t.name)
            if layer and role not in PROTECTED_ROLES:
                role = (
                    f"band{min(bands - 1, int(layer[1]) * bands // max(1, self.n_layers))}.{role}"
                )
            groups[role].append(t.name)
        self._groups = groups
        alone = {(g, kind): dict.fromkeys(groups[g], kind) for g in groups for kind in SOLO_TIERS}
        return {("", "q8_0"): {}, **alone}

    def learn_sensitivity(self, measured: Mapping[tuple[str, str], float]) -> None:
        base = measured[("", "q8_0")]
        scales = {}
        for group, names in self._groups.items():
            tensors = []
            for n in names:
                tensor = self.hdr.tensor_map[n]
                if tensor.dims:
                    tensors.append(tensor)
            pairs = [
                (
                    sum(math.prod(t.dims) * 4.0 ** -_bits(t.dims[0], kind) for t in tensors),
                    max(kld - base, 0.0),
                )
                for (g, kind), kld in measured.items()
                if g == group
            ]
            square = sum(e * e for e, _ in pairs)
            scales[group] = sum(e * k for e, k in pairs) / square if square else 0.0
        known = sorted(s for s in scales.values() if s > 0.0)
        if not known:
            raise ActuatorRefusal("Measured KL shifts give no positive sensitivity.")
        self.weights = dict.fromkeys(self.hdr.tensor_map, known[len(known) // 2])
        for group, names in self._groups.items():
            self.weights.update(dict.fromkeys(names, scales[group]))

    def _room(self, target: int) -> int:
        return target - self.kv_bytes - _reserve(target) - self.fixed_bytes

    def _offload(self, sizes: Mapping[str, int], room: float) -> tuple[int, frozenset[str]] | None:
        layers: dict[int, list[str]] = defaultdict(list)
        for name in sizes:
            found = _ROUTED.match(name)
            if found:
                layers[int(found[1])].append(name)
        total = sum(sizes.values())
        if self.cpu_moe in (None, 0) or not layers:
            return 0, frozenset()
        auto = isinstance(self.cpu_moe, str)
        if auto and (math.isinf(room) or total <= room):
            return 0, frozenset()
        moved: list[str] = []
        in_ram = 0
        count = 0
        for layer in sorted(layers):
            if (auto and total - in_ram <= room) or (not auto and layer >= int(self.cpu_moe)):
                break
            moved += layers[layer]
            in_ram += sum(sizes[n] for n in layers[layer])
            count = layer + 1
        if math.isinf(room):
            return int(self.cpu_moe), frozenset(moved)
        fits = total - in_ram <= room and in_ram <= self.spare_ram
        return (count, frozenset(moved)) if fits else None

    def _mask(
        self,
        kinds: Mapping[str, str],
        target: int,
        *,
        base: str = "q8_0",
        offload: tuple[int, frozenset[str]] = (0, frozenset()),
        selection: dict[str, Any] | None = None,
    ) -> AllocationMask:
        roles: dict[str, Counter[str]] = defaultdict(Counter)
        for name, kind in kinds.items():
            roles[self.role(name)][kind] += 1
        sizes = {n: self.nbytes(n, k) for n, k in kinds.items()}
        on_gpu = sum(s for n, s in sizes.items() if n not in offload[1])
        chosen = {n: kinds[n] for n in self.free if base != "q8_0" or kinds[n] != "q8_0"}
        return AllocationMask(
            schema=ALLOCATION_SCHEMA,
            target_vram_bytes=target,
            context_length=self.context,
            kv_quant=self.kv_quant,
            estimated_kv_bytes=self.kv_bytes,
            estimated_file_bytes=self.hdr.data_offset + sum(sizes.values()),
            estimated_total_vram_bytes=on_gpu + self.kv_bytes + _reserve(target),
            calibration_mode=self.calibration_mode,
            alloc_mode=self.alloc_mode,
            base_quant=base,
            source_sha256=self.source_sha256,
            tensor_types=dict(kinds),
            tensor_type_overrides=chosen,
            role_summary=roles,
            layout_sha256=layout_sha256(self.hdr),
            kv_quant_v=self.kv_quant_v,
            cpu_moe_layers=offload[0],
            selection=selection,
        )

    def _infeasible(self, target: int, needs: int, tier: str | None = None) -> ActuatorRefusal:
        is_moe = any(_ROUTED.match(n) for n in self.free)
        matrix = self.quantizer.imatrix is not None
        options = (
            (self.context > 2048, "--context 2048", {"context": 2048}),
            (self.kv_quant in _FLOATS, "--kv-quant q8_0", {"kv_quant": "q8_0"}),
            (is_moe and self.cpu_moe in (None, 0), "--cpu-moe auto", {"cpu_moe": "auto"}),
            (not matrix, "--imatrix", {"imatrix": True}),
        )
        hints = ", ".join([*(f for ok, f, _ in options if ok), "a smaller model"])
        facts = {
            "min_bytes": needs,
            "target_bytes": target,
            "kv_bytes": self.kv_bytes,
            "leanest_tier": tier,
            "is_moe": is_moe,
            "has_imatrix": matrix,
        }
        return ActuatorRefusal(
            f"cannot fit this model within --target-vram {target / _GIB:.2f} GiB: even "
            f"{tier or 'the leanest plan'} needs {needs / _GIB:.2f} GiB total VRAM (weights + "
            f"{self.kv_bytes / _GIB:.2f} GiB KV + reserve). Try {hints}. Nothing was quantized.",
            code="budget_infeasible",
            facts=facts,
            remedies=[{"set": c} for ok, _, c in options if ok],
        )

    def _filled(self, target: int) -> AllocationMask:
        room = self._room(target)
        smallest = {n: r[0].nbytes for n, r in self.frontiers.items()}
        offload = self._offload(smallest, room)
        if offload is not None:
            on_gpu = {n: r for n, r in self.frontiers.items() if n not in offload[1]}
            in_ram = {n: r for n, r in self.frontiers.items() if n in offload[1]}
            chosen = _water_fill(on_gpu, room, self._priority)
            cap = int(min(self.spare_ram, sum(r[-1].nbytes for r in in_ram.values())))
            rest = None if chosen is None else _water_fill(in_ram, cap, self._priority)
            if chosen is not None and rest is not None:
                merged = {**self.fixed, **chosen, **rest}
                kinds = {t.name: merged[t.name] for t in self.hdr.tensors}
                return self._mask(kinds, target, offload=offload)
        needs = self.fixed_bytes + sum(smallest.values()) + self.kv_bytes + _reserve(target)
        raise self._infeasible(target, needs)

    def water_fill(self, target: int) -> AllocationMask:
        mask = self._filled(target)
        over = (self.quantizer.size(mask) or 0) - mask.estimated_file_bytes
        return self._filled(target - over - 65536) if 0 < over < target - 65536 else mask

    def _tier(self, tier: Tier, target: int) -> tuple[AllocationMask, bool]:
        listed = self.presets.get(tier.base_type, self.presets["q8_0"])
        kinds = {}
        for t in self.hdr.tensors:
            role = _role(t.name)[0]
            if t.name in self.fixed or role == "fixed":
                kinds[t.name] = self.fixed.get(t.name, listed[t.name])
                continue
            wanted = tier.wants(
                role, edge=self._edge(t.name), routed=_ROUTED.match(t.name) is not None
            )
            kinds[t.name] = _fitting_type(int(t.dims[0]), wanted)
        sizes = {n: self.nbytes(n, kinds[n]) for n in self.free}
        offload = self._offload(sizes, self._room(target) if target else math.inf)
        sel = {"allocator": "tiers", "tier": tier.name}
        mask = self._mask(
            kinds, target, base=tier.base_type, offload=offload or (0, frozenset()), selection=sel
        )
        return mask, not target or (
            offload is not None and mask.estimated_total_vram_bytes <= target
        )

    @property
    def _tiers(self) -> list[Tier]:
        return [t for t in TIERS if self.quantizer.imatrix or not t.requires_imatrix]

    def tiers(self, target: int) -> AllocationMask:
        for tier in self._tiers:
            mask, fits = self._tier(tier, target)
            if fits:
                size = self.quantizer.size(mask)
                if size is not None:
                    mask.estimated_total_vram_bytes += size - mask.estimated_file_bytes
                    mask.estimated_file_bytes = size
                    fits = mask.estimated_total_vram_bytes <= target
            if fits:
                return mask
        raise self._infeasible(target, mask.estimated_total_vram_bytes, tier.name)

    def _best_preset(self, target: int) -> tuple[str, AllocationMask] | None:
        fitting: list[tuple[str, AllocationMask]] = []
        for preset, kinds in self.presets.items():
            mask = self._mask(kinds, target)
            missing_imatrix = {
                n for n, q in kinds.items() if q in _NEEDS_IMATRIX and n not in self._imatrix_names
            }
            if missing_imatrix <= _NO_IMATRIX and mask.estimated_total_vram_bytes <= target:
                fitting.append((preset, mask))
        return max(fitting, key=lambda f: f[1].estimated_total_vram_bytes, default=None)

    def fit(
        self, target: int, measure: Callable[[Mapping[str, AllocationMask]], Mapping[str, float]]
    ) -> AllocationMask:
        offloads = self.cpu_moe not in (None, 0) or self.kv_quant_v is not None
        weighted = self.quantizer.imatrix is not None or self.alloc_mode == "kl-surrogate"
        if offloads and not weighted:
            return self.tiers(target)
        try:
            ours = self.water_fill(target)
        except ActuatorRefusal as exc:
            if exc.code != "budget_infeasible" or not offloads:
                raise
            return self.tiers(target)
        rival = None if ours.cpu_moe_layers else self._best_preset(target)
        selection: dict[str, Any] = {"allocator": "water-fill", "anchor": rival and rival[0]}
        if rival is None or ours.tensor_types == rival[1].tensor_types:
            ours.selection = {**selection, "chosen": "dynamic", "candidates": []}
            return ours
        plans = {"dynamic": ours, rival[0]: rival[1]}
        kld = measure(plans)
        won = "dynamic" if kld["dynamic"] < kld[rival[0]] else rival[0]
        chosen = plans[won]
        chosen.measured_kld = min(kld.values())
        cands = [
            {"label": n, "estimated_file_bytes": m.estimated_file_bytes, "probe_kld": kld[n]}
            for n, m in plans.items()
        ]
        chosen.selection = {**selection, "chosen": won, "candidates": cands}
        return chosen

    def search(
        self, max_kld: float, judge: Callable[[AllocationMask], float], target: int
    ) -> tuple[AllocationMask, list[dict[str, Any]]]:
        plans: list[tuple[str, AllocationMask]] = []
        for tier in self._tiers:
            mask, fits = self._tier(tier, target)
            if fits:
                plans.append((tier.name, mask))
        if not plans:
            raise self._infeasible(target, 0)
        trials: list[dict[str, Any]] = []
        best = None
        low = 0
        high = len(plans) - 1
        while low <= high and len(trials) < _KLD_PASSES:
            middle = (low + high) // 2
            name, mask = plans[middle]
            mask.measured_kld = kld = float(judge(mask))
            trials.append(
                {
                    "tier_name": name,
                    "base_type": mask.base_quant,
                    "kld_mean": kld,
                    "estimated_bytes": mask.estimated_file_bytes,
                }
            )
            if kld <= max_kld:
                best = mask
                low = middle + 1
            else:
                high = middle - 1
        if best is not None:
            return best, trials
        near = min(trials, key=lambda t: t["kld_mean"], default={})
        facts = {
            "max_kld": max_kld,
            "allocator": "tiers",
            "best_kld": near.get("kld_mean"),
            "best_base_type": near.get("base_type"),
            "best_tier": near.get("tier_name"),
            "trials": trials,
        }
        raise ActuatorRefusal(
            f"no dynamic GGUF plan (tiers) achieved mean KLD <= {max_kld:.4f} within {len(trials)} trial(s); "
            f"best was {near.get('base_type')} at KLD={near.get('kld_mean', math.nan):.4f}. "
            "Raise --max-kld or export --quant f16.",
            code="max_kld_unmet",
            facts=facts,
        )


def _reserve(target: int) -> int:
    return max(_VRAM_RESERVE, target // 10)

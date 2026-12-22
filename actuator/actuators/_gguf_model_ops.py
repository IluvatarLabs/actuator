"""GGUF byte estimator, imatrix readers, dry-run size probing, and MTP architecture detection."""

from __future__ import annotations

import ast
import json
import math
import re
import struct
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.errors import ActuatorRefusal

if TYPE_CHECKING:
    from actuator.actuators._gguf_model import GGUFInventory, TensorMeta, WaterFillRole

_DRY_RUN_LINE = re.compile(
    r"^\[\s*\d+/\s*\d+\]\s+(?P<name>\S+)\s+-\s+\[[^\]]*\],\s+type\s+=\s+(?P<cur>\S+),\s+"
    r"size\s+=\s+[\d.]+\s+MiB(?:\s+->\s+[\d.]+\s+MiB\s+\((?P<new>[^)\s]+)\))?"
)


@dataclass(frozen=True)
class ImatrixStat:
    name: str
    n_entries: int
    n_calls: int
    mean_energy: float
    peak_energy: float
    peak_to_mean: float
    kurtosis: float
    sensitivity: float


def measure_quant_size_dry_run(
    quantize_bin: str | Path,
    base_gguf: str | Path,
    base_type: str,
    *,
    tensor_type_file: str | Path | None = None,
    imatrix_path: str | Path | None = None,
    cwd: str | Path | None = None,
) -> int:
    from actuator.actuators import _gguf_model as _gm

    cmd = [str(Path(quantize_bin).expanduser().resolve())]
    if imatrix_path is not None:
        cmd.extend(["--imatrix", str(Path(imatrix_path).expanduser().resolve())])
    if tensor_type_file is not None:
        cmd.extend(["--tensor-type-file", str(Path(tensor_type_file).expanduser().resolve())])
    cmd.extend(["--dry-run", str(Path(base_gguf).expanduser().resolve()), base_type.upper()])
    if cwd is not None:
        done = subprocess.run(
            cmd, capture_output=True, text=True, errors="replace", check=False, cwd=cwd
        )
    else:
        with tempfile.TemporaryDirectory(prefix=".actuator-dryrun-cwd-") as empty_dir:
            done = subprocess.run(
                cmd, capture_output=True, text=True, errors="replace", check=False, cwd=empty_dir
            )
    combined = f"{done.stdout}\n{done.stderr}"
    if done.returncode != 0:
        tail = "\n".join(combined.strip().splitlines()[-10:])
        raise ActuatorRefusal(
            f"llama-quantize --dry-run exited {done.returncode} for {base_type}: {tail}",
            facts={"returncode": done.returncode, "base_type": base_type},
        )
    measured = _gm.parse_dry_run_bytes(combined)
    if measured is None:
        raise ActuatorRefusal(
            f"could not parse quantized size from llama-quantize --dry-run output for {base_type}.",
            facts={"base_type": base_type},
        )
    return measured


class GGUFByteModel:
    """Exact GGUF file-size and runtime VRAM estimator with fallback & hybrid KV-cache accounting."""

    def __init__(
        self,
        inventory: GGUFInventory,
        *,
        context_length: int = 4096,
        kv_quant: str = "f16",
        kv_quant_v: str | None = None,
        runtime_overhead_bytes: int | None = None,
    ) -> None:
        from actuator.actuators import _gguf_model as _gm

        self.inventory = inventory
        self.context_length = int(context_length)
        self.kv_quant = _gm._validate_kv_dtype(kv_quant, field_name="kv_quant")
        self.kv_quant_v = (
            _gm._validate_kv_dtype(kv_quant_v, field_name="kv_quant_v")
            if kv_quant_v is not None
            else None
        )
        self.header_bytes = int(inventory.data_offset)
        self.kv_cache_bytes = _gm.estimate_kv_cache_bytes(
            inventory,
            context_length=self.context_length,
            kv_quant=self.kv_quant,
            kv_quant_v=self.kv_quant_v,
        )
        self.runtime_overhead_bytes = (
            int(runtime_overhead_bytes)
            if runtime_overhead_bytes is not None
            else _gm.estimate_runtime_overhead_bytes(inventory, context_length=self.context_length)
        )
        self._roles: dict[str, WaterFillRole] = {
            t.name: (
                "norm_or_fixed"
                if len(t.dims) <= 1
                else _gm.classify_tensor_role(t.name, inventory.n_layers)
            )
            for t in inventory.tensors
        }
        self._total_elements = sum(t.n_elements for t in inventory.tensors)

    def role_of(self, tensor_name: str) -> WaterFillRole:
        from actuator.actuators import _gguf_model as _gm

        return self._roles.get(tensor_name) or _gm.classify_tensor_role(
            tensor_name, self.inventory.n_layers
        )

    def tensor_bytes(self, tensor: TensorMeta, quant_type: str) -> int:
        from actuator.actuators import _gguf_model as _gm

        if self._roles.get(tensor.name, "mlp_gate_up") == "norm_or_fixed" or len(tensor.dims) <= 1:
            fixed = tensor.ggml_type if tensor.ggml_type in _gm.GGML_BLOCK_SPECS else "f32"
            return _gm.estimate_tensor_bytes(tensor.dims, fixed, alignment=self.inventory.alignment)
        return _gm.estimate_tensor_bytes(
            tensor.dims, quant_type, alignment=self.inventory.alignment
        )

    def estimate_weights_bytes(
        self, assignment: Mapping[str, str], *, default_type: str = "q4_k_m"
    ) -> int:
        return sum(
            self.tensor_bytes(t, assignment.get(t.name, default_type))
            for t in self.inventory.tensors
        )

    def estimate_file_bytes(
        self, assignment: Mapping[str, str], *, default_type: str = "q4_k_m"
    ) -> int:
        return self.header_bytes + self.estimate_weights_bytes(
            assignment, default_type=default_type
        )

    def estimate_total_vram_bytes(
        self, assignment: Mapping[str, str], *, default_type: str = "q4_k_m"
    ) -> int:
        return (
            self.estimate_weights_bytes(assignment, default_type=default_type)
            + self.kv_cache_bytes
            + self.runtime_overhead_bytes
        )

    def effective_bpw(
        self, assignment: Mapping[str, str], *, default_type: str = "q4_k_m"
    ) -> float:
        return (self.estimate_weights_bytes(assignment, default_type=default_type) * 8.0) / max(
            self._total_elements, 1
        )


def _unpack_numeric_tensor(
    stream: Any, data_offset: int, tensor: TensorMeta, path: Path
) -> list[float]:
    stream.seek(data_offset + tensor.offset)
    cnt = tensor.n_elements
    if cnt <= 0:
        return []
    fmts = {"f32": ("f", 4), "f16": ("e", 2), "f64": ("d", 8), "i32": ("i", 4), "i64": ("q", 8)}
    spec = fmts.get(tensor.ggml_type)
    if spec is None:
        raise ActuatorRefusal(
            f"Unsupported imatrix tensor type {tensor.ggml_type!r} for {tensor.name} in {path}."
        )
    raw = stream.read(cnt * spec[1])
    if len(raw) != cnt * spec[1]:
        raise ActuatorRefusal(f"Truncated imatrix tensor {tensor.name} in {path}.")
    return [float(v) for v in struct.unpack(f"<{cnt}{spec[0]}", raw)]


def _summarize_energies(name: str, energies: Sequence[float], n_calls: int) -> ImatrixStat:
    n = len(energies)
    if n == 0:
        return ImatrixStat(name, 0, max(int(n_calls), 0), 0.0, 0.0, 1.0, 0.0, 1e-12)
    finite = [float(x) if math.isfinite(x) and x >= 0.0 else 0.0 for x in energies]
    mean_e = sum(finite) / n
    peak_e = max(finite)
    p2m = peak_e / max(mean_e, 1e-12) if peak_e > 0.0 else 1.0
    m2 = sum((x - mean_e) ** 2 for x in finite) / n
    kurt = (sum((x - mean_e) ** 4 for x in finite) / n / (m2 * m2) - 3.0) if m2 > 1e-24 else 0.0
    sens = max(mean_e, 1e-12) * (1.0 + 0.15 * math.log1p(max(p2m - 1.0, 0.0)))
    return ImatrixStat(name, n, max(int(n_calls), 0), mean_e, peak_e, p2m, kurt, sens)


def _read_binary_imatrix(path: Path) -> dict[str, ImatrixStat]:
    def _rx(fh: Any, n: int) -> bytes:
        data = fh.read(n)
        if len(data) != n:
            raise ActuatorRefusal(
                f"Truncated binary imatrix {path}: wanted {n}B, got {len(data)}B."
            )
        return data

    stats: dict[str, ImatrixStat] = {}
    with path.open("rb") as fh:
        (n_entries,) = struct.unpack("<i", _rx(fh, 4))
        if n_entries <= 0 or n_entries > 200_000:
            raise ActuatorRefusal(f"Invalid binary imatrix entry count {n_entries} in {path}.")
        for _ in range(n_entries):
            (nlen,) = struct.unpack("<i", _rx(fh, 4))
            if nlen <= 0 or nlen > 4096:
                raise ActuatorRefusal(
                    f"Invalid binary imatrix tensor name length {nlen} in {path}."
                )
            name = _rx(fh, nlen).decode("utf-8", errors="replace")
            ncall, nval = struct.unpack("<ii", _rx(fh, 8))
            if nval < 0 or nval > 10_000_000:
                raise ActuatorRefusal(
                    f"Invalid binary imatrix value count {nval} for {name} in {path}."
                )
            vals = list(struct.unpack(f"<{nval}f", _rx(fh, 4 * nval))) if nval > 0 else []
            denom = float(max(ncall, 1))
            stats[name] = _summarize_energies(name, [v / denom for v in vals], ncall)
    return stats


def read_imatrix_importance(imatrix_path: str | Path) -> dict[str, ImatrixStat]:
    """Read per-tensor activation energy from ``imatrix.gguf`` or flat binary imatrix."""
    from actuator.actuators._gguf_model import read_gguf_inventory

    path = Path(imatrix_path)
    if not path.is_file():
        raise ActuatorRefusal(
            f"Importance matrix file does not exist: {path}.", facts={"path": str(path)}
        )
    try:
        inv = read_gguf_inventory(path, compute_sha256=False)
    except ActuatorRefusal:
        return _read_binary_imatrix(path)
    sum2_t = {t.name[: -len(".in_sum2")]: t for t in inv.tensors if t.name.endswith(".in_sum2")}
    cnt_t = {t.name[: -len(".counts")]: t for t in inv.tensors if t.name.endswith(".counts")}
    stats: dict[str, ImatrixStat] = {}
    with path.open("rb") as stream:
        for base_name, st in sum2_t.items():
            in_sum2 = _unpack_numeric_tensor(stream, inv.data_offset, st, path)
            counts = (
                _unpack_numeric_tensor(stream, inv.data_offset, cnt_t[base_name], path)
                if base_name in cnt_t
                else [1.0]
            ) or [1.0]
            n_sum = len(in_sum2)
            n_cnt = len(counts)
            if n_cnt == 1:
                energies = [v / max(counts[0], 1.0) for v in in_sum2]
                n_calls = round(counts[0])
            elif n_cnt == n_sum:
                energies = [v / max(c, 1.0) for v, c in zip(in_sum2, counts, strict=True)]
                n_calls = round(sum(counts) / max(n_cnt, 1))
            elif n_cnt > 0 and n_sum % n_cnt == 0:
                stride = n_sum // n_cnt
                energies = [in_sum2[i] / max(counts[i // stride], 1.0) for i in range(n_sum)]
                n_calls = round(sum(counts))
            else:
                denom = max(sum(counts) / max(n_cnt, 1), 1.0)
                energies = [v / denom for v in in_sum2]
                n_calls = round(denom)
            stats[base_name] = _summarize_energies(base_name, energies, n_calls)
    return stats


read_imatrix = read_imatrix_importance


def preset_type_maps(
    base_gguf: str | Path,
    presets: Sequence[str],
    *,
    quantize_bin: str | Path,
    imatrix_path: str | Path | None = None,
    cwd: str | Path | None = None,
    inventory: GGUFInventory | None = None,
) -> dict[str, dict[str, str]]:
    from actuator.actuators._gguf_model import GGML_BLOCK_SPECS, read_gguf_inventory

    base = Path(base_gguf).absolute()
    tool = Path(quantize_bin).absolute()
    inv = inventory if inventory is not None else read_gguf_inventory(base)
    names = [t.name for t in inv.tensors]
    maps: dict[str, dict[str, str]] = {}
    for preset in presets:
        key = str(preset).strip().lower()
        cmd = [
            str(tool),
            "--dry-run",
            *(
                ["--imatrix", str(Path(imatrix_path).absolute())]
                if imatrix_path is not None
                else []
            ),
            str(base),
            key.upper(),
        ]
        done = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            cwd=None if cwd is None else str(cwd),
        )
        if done.returncode != 0:
            raise ActuatorRefusal(
                f"llama-quantize --dry-run {key.upper()} failed (exit {done.returncode}).",
                facts={"preset": key, "exit": done.returncode, "stderr": done.stderr[-2000:]},
            )
        listed = {
            m.group("name"): (m.group("new") or m.group("cur")).lower()
            for ln in f"{done.stdout}\n{done.stderr}".splitlines()
            if (m := _DRY_RUN_LINE.match(ln.strip()))
        }
        missing = [n for n in names if n not in listed]
        unknown = sorted(
            {listed[n] for n in names if n in listed and listed[n] not in GGML_BLOCK_SPECS}
        )
        if missing or unknown:
            raise ActuatorRefusal(
                (
                    f"llama-quantize --dry-run {key.upper()} omitted/unknown types for "
                    f"{base.name} ({len(missing)} missing, unknown: "
                    f"{', '.join(unknown) or 'none'})."
                ),
                facts={"preset": key, "missing": missing[:20], "unknown_types": unknown},
            )
        maps[key] = {n: listed[n] for n in names}
    return maps


def _converter_mtp_architectures(converter_path: Path) -> set[str]:
    script = converter_path.read_text(encoding="utf-8", errors="replace")
    if "--no-nextn" not in script and "--mtp" not in script:
        return set()
    pkg = converter_path.parent / "conversion"
    sources = sorted(pkg.glob("*.py")) if pkg.is_dir() else [converter_path]
    bases: dict[str, list[str]] = {}
    mtp_flag: dict[str, bool] = {}
    arch_cls: dict[str, str] = {}
    for src in sources:
        try:
            tree = ast.parse(src.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            bases[node.name] = [
                b.id if isinstance(b, ast.Name) else b.attr
                for b in node.bases
                if isinstance(b, (ast.Name, ast.Attribute))
            ]
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "register"
                ):
                    for arg in dec.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            arch_cls[arg.value] = node.name
            for st in node.body:
                val = st.value if isinstance(st, (ast.Assign, ast.AnnAssign)) else None
                tgt_ok = (
                    isinstance(st, ast.Assign)
                    and any(
                        isinstance(t, ast.Name) and t.id == "supports_mtp_export"
                        for t in st.targets
                    )
                ) or (
                    isinstance(st, ast.AnnAssign)
                    and isinstance(st.target, ast.Name)
                    and st.target.id == "supports_mtp_export"
                )
                if tgt_ok and isinstance(val, ast.Constant) and isinstance(val.value, bool):
                    mtp_flag[node.name] = val.value

    def _has_mtp(cls_name: str, seen: set[str]) -> bool:
        if cls_name in mtp_flag:
            return mtp_flag[cls_name]
        if cls_name in seen:
            return False
        seen.add(cls_name)
        return any(_has_mtp(b, seen) for b in bases.get(cls_name, ()))

    return {arch for arch, cls_name in arch_cls.items() if _has_mtp(cls_name, set())}


def supports_mtp_flag(
    model_dir: str | Path,
    converter_path: str | Path | None = None,
    *,
    tools_dir: str | Path | None = None,
) -> bool:
    cfg_file = Path(model_dir) / "config.json"
    if not cfg_file.is_file():
        return False
    try:
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(cfg, dict):
        return False
    merged = {**cfg, **cfg["text_config"]} if isinstance(cfg.get("text_config"), dict) else cfg
    if (
        not isinstance(merged.get("num_nextn_predict_layers"), int)
        or merged["num_nextn_predict_layers"] <= 0
    ):
        return False
    archs = cfg.get("architectures")
    if not isinstance(archs, list) or not archs:
        return False
    if converter_path is not None:
        conv = Path(converter_path)
    elif tools_dir is not None:
        conv = Path(tools_dir) / "convert" / "convert_hf_to_gguf.py"
    else:
        from actuator.actuators._gguf_tools import locate_tools

        conv = locate_tools() / "convert" / "convert_hf_to_gguf.py"
    return conv.is_file() and str(archs[0]) in _converter_mtp_architectures(conv)

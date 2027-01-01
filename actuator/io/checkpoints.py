"""Checkpoint completeness validation and safetensors header parsing (stdlib only)."""

from __future__ import annotations

import functools
import json
import math
import re
import zipfile
from collections.abc import Collection, Iterable, Iterator
from pathlib import Path
from typing import Any, NamedTuple, NoReturn

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import read_json

MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
_DTYPES = {
    4: ("F4",),
    6: ("F6_E2M3", "F6_E3M2"),
    8: ("BOOL", "U8", "I8", "F8_E5M2", "F8_E4M3", "F8_E8M0", "F8_E4M3FNUZ", "F8_E5M2FNUZ"),
    16: ("I16", "U16", "F16", "BF16"),
    32: ("I32", "U32", "F32"),
    64: ("I64", "U64", "F64", "C64"),
}
SAFETENSORS_DTYPE_BITS: dict[str, int] = {
    name: bits for bits, names in _DTYPES.items() for name in names
}


class SafetensorsTensor(NamedTuple):
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int


class SafetensorsHeader(NamedTuple):
    tensors: dict[str, SafetensorsTensor]
    metadata: dict[str, str]
    data_start: int


def _counts(value: Any) -> bool:
    return isinstance(value, list) and all(type(n) is int and n >= 0 for n in value)


def read_safetensors_header(
    path: str | Path,
    *,
    max_header_bytes: int | None = MAX_SAFETENSORS_HEADER_BYTES,
) -> SafetensorsHeader:
    """Parse and strictly validate a safetensors header and byte layout without loading weights."""
    target = Path(path)

    def refuse(why: str) -> NoReturn:
        raise ActuatorRefusal(
            f"safetensors file {target} {why}.", code="refused", facts={"path": str(target)}
        )

    try:
        size = target.stat().st_size
        with target.open("rb") as stream:
            head = stream.read(8)
            if len(head) < 8:
                refuse("is shorter than its 8-byte header length")
            length = int.from_bytes(head, "little")
            if max_header_bytes is not None and length > max_header_bytes:
                refuse(f"declares a {length:,}-byte header, over the {max_header_bytes:,} cap")
            if length > size - 8:
                refuse(f"declares a {length:,}-byte header but holds {size - 8:,} bytes after it")
            raw = stream.read(length)
        header = json.loads(raw.decode("utf-8"))
    except OSError as exc:
        refuse(f"cannot be read ({exc})")
    except ValueError as exc:
        refuse(f"has an unreadable JSON header ({exc})")
    if not isinstance(header, dict):
        refuse("has a header that is not a JSON object")
    metadata = header.pop("__metadata__", None) or {}
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        refuse("has a __metadata__ that is not an object of strings")
    tensors: dict[str, SafetensorsTensor] = {}
    for name, entry in header.items():
        if not isinstance(entry, dict):
            refuse(f"has a non-object entry for tensor {name!r}")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        span = entry.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in SAFETENSORS_DTYPE_BITS:
            refuse(f"gives tensor {name!r} the unknown dtype {dtype!r}")
        if not _counts(shape):
            refuse(f"gives tensor {name!r} the invalid shape {shape!r}")
        if not _counts(span) or len(span) != 2 or span[0] > span[1]:
            refuse(f"gives tensor {name!r} the invalid data_offsets {span!r}")
        held = span[1] - span[0]
        needs = math.prod(shape) * SAFETENSORS_DTYPE_BITS[dtype] / 8
        if held != needs:
            refuse(
                f"gives tensor {name!r} {held} bytes where its {dtype} shape {shape} needs {needs:g}"
            )
        tensors[name] = SafetensorsTensor(dtype, tuple(shape), span[0], span[1])
    end = 0
    for name, tensor in sorted(tensors.items(), key=lambda item: item[1][2:]):
        if tensor.begin != end:
            refuse(f"has a gap or overlap at tensor {name!r} (byte {tensor.begin}, not {end})")
        end = tensor.end
    if 8 + length + end != size:
        refuse(f"holds {size - 8 - length:,} data bytes where its tensors cover {end:,}")
    return SafetensorsHeader(tensors, metadata, 8 + length)


def safetensors_tensors(
    path: str | Path, *, longest_header: int | None = MAX_SAFETENSORS_HEADER_BYTES
) -> int | None:
    try:
        return len(read_safetensors_header(path, max_header_bytes=longest_header).tensors)
    except ActuatorRefusal:
        return None


def safetensors_shards(
    directory: Path, *, exclude: Collection[str] = ()
) -> tuple[dict[str, Path], list[Path]]:
    """Indexed ``weight_map`` (when present) and ordered safetensors shards in ``directory``."""
    index = read_json(directory / "model.safetensors.index.json")
    listed = index.get("weight_map") if isinstance(index, dict) else None
    if isinstance(listed, dict):
        weight_map = {
            str(k): directory / f
            for k, f in listed.items()
            if isinstance(f, str) and (directory / f).is_file()
        }
        if weight_map:
            return weight_map, list(dict.fromkeys(weight_map.values()))
    shards = sorted(directory.glob("model*.safetensors")) or sorted(
        p for p in directory.glob("*.safetensors") if p.name not in exclude
    )
    return {}, shards


def _fsdp_weights(checkpoint: Path) -> Iterator[Path]:
    for entry in sorted(checkpoint.iterdir()):
        if entry.name.startswith("pytorch_model_fsdp") and (
            entry.is_dir() or re.fullmatch(r"pytorch_model_fsdp(.*_rank.*)?\.bin", entry.name)
        ):
            yield entry


def is_fsdp_checkpoint(checkpoint: str | Path) -> bool:
    try:
        return any(_fsdp_weights(Path(checkpoint)))
    except OSError:
        return False


def random_state_ranks(checkpoint: str | Path) -> list[int]:
    matches = (
        re.fullmatch(r"rng_state_(\d+)\.pth", p.name)
        for p in Path(checkpoint).glob("rng_state_*.pth")
    )
    return sorted(int(m[1]) for m in matches if m)


def is_torch_archive_whole(path: str | Path) -> bool:
    target = Path(path)
    try:
        size = target.stat().st_size
        with target.open("rb") as stream:
            magic = stream.read(4)
        if len(magic) > 1 and magic[0] == 0x80:
            return 1 <= magic[1] <= 5
        if magic != b"PK\x03\x04":
            return False
        with zipfile.ZipFile(target) as archive:
            held = archive.infolist()
    except (zipfile.BadZipFile, OSError, ValueError):
        return False
    return bool(held) and all(0 <= e.header_offset <= size - e.compress_size for e in held)


class _Problem(Exception):
    pass


def _json_object(path: Path, *, required: bool = True) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if required:
            raise _Problem(f"its {path.name} is missing") from None
        return {}
    except (OSError, ValueError):
        found = None
    if not isinstance(found, dict):
        raise _Problem(f"its {path.name} is unreadable")
    return found


def _check_saved(
    paths: Iterable[Path], *, longest_header: int | None = MAX_SAFETENSORS_HEADER_BYTES
) -> None:
    for path in paths:
        if path.is_dir():
            written = next(
                (path / n for n in (".metadata", "__0.metadata") if (path / n).is_file()), None
            )
            if written is None or not written.read_bytes().endswith(b"."):
                raise _Problem(
                    f"its {path.name} folder was not saved whole (its .metadata, written last, is missing or cut short)"
                )
        elif path.is_file():
            whole = (
                functools.partial(safetensors_tensors, longest_header=longest_header)
                if path.suffix == ".safetensors"
                else is_torch_archive_whole
            )
            if not whole(path):
                raise _Problem(f"its {path.name} is cut short or empty")


def _check_weights(checkpoint: Path) -> None:
    if is_fsdp_checkpoint(checkpoint):
        return _check_saved(_fsdp_weights(checkpoint))
    for single in ("model.safetensors", "pytorch_model.bin"):
        if (checkpoint / single).is_file():
            return _check_saved([checkpoint / single])
    names = ("adapter_model.safetensors", "adapter_model.bin")
    folders = [e for e in sorted(checkpoint.iterdir()) if e.is_dir()]
    found = []
    for folder in [*folders, checkpoint]:
        weights = next((folder / n for n in names if (folder / n).is_file()), None)
        if weights is not None:
            found.append(weights)
    if len(found) > 1:
        found = [w for w in found if w.parent != checkpoint]
    if found:
        for weights in found:
            try:
                _json_object(weights.with_name("adapter_config.json"), required=False)
                _check_saved([weights])
            except _Problem as exc:
                if weights.parent == checkpoint:
                    raise
                raise _Problem(str(exc).replace("its ", f"its {weights.parent.name}/", 1)) from None
        return None
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if not (checkpoint / name).is_file():
            continue
        shards = _json_object(checkpoint / name).get("weight_map", "")
        if shards == "":
            raise _Problem(f"its {name} is unreadable")
        if not isinstance(shards, dict) or not shards:
            raise _Problem(f"its {name} names no weight shards")
        for shard in sorted(set(map(str, shards.values()))):
            if not (checkpoint / shard).is_file():
                raise _Problem(f"its {name} names {shard}, which is missing")
            _check_saved([checkpoint / shard])
        return None
    raise _Problem("its model or adapter weights are missing")


def _check_step(state: dict[str, Any], name: str, *keys: str) -> None:
    step = next((state[k] for k in keys if k in state), None)
    if type(step) is not int or step < 0:
        raise _Problem(f"its {name} records no valid {keys[0]} ({step!r})")


def _check(checkpoint: Path) -> None:
    state = _json_object(checkpoint / "trainer_state.json")
    _check_step(state, "trainer_state.json", "global_step")
    if state.get("engine") == "mlx":
        adapter = checkpoint / str(state.get("adapter_file") or "adapters.safetensors")
        if not adapter.is_file():
            raise _Problem(f"its {adapter.name} is missing")
        _check_saved([adapter], longest_header=None)
        _json_object(checkpoint / "adapter_config.json")
        return None
    _json_object(checkpoint / "config.json", required=False)
    _check_weights(checkpoint)
    states = ("optimizer.pt", "optimizer.bin", "scheduler.pt", "scaler.pt", "rng_state.pth")
    _check_saved(
        e
        for e in sorted(checkpoint.iterdir())
        if e.name in states
        or re.fullmatch(r"optimizer.*_rank.*\.bin|rng_state_\d+\.pth", e.name)
        or (e.is_dir() and "optimizer" in e.name)
    )
    branches = checkpoint / "graft_branches.pt"
    g_cfg = checkpoint / "graft_config.json"
    optims = [checkpoint / n for n in ("split_moment_optimizer.pt", "graft_optim.pt")]
    if any(p.exists() for p in (branches, g_cfg, *optims)):
        if not _json_object(g_cfg):
            raise _Problem("its graft_config.json is unreadable")
        if not branches.is_file():
            raise _Problem("its graft_branches.pt is missing")
        _check_saved([branches, *optims])
    return None


def checkpoint_problem(checkpoint: str | Path) -> str | None:
    folder = Path(checkpoint)
    if not folder.exists():
        return "does not exist"
    if not folder.is_dir():
        return "is not a checkpoint folder"
    try:
        _check(folder)
    except _Problem as exc:
        return str(exc)
    return None


def refuse_unresumable(
    checkpoint: str | Path, *, error_cls: type[Exception] = ActuatorRefusal
) -> None:
    path = Path(checkpoint)
    problem = checkpoint_problem(path)
    if problem is None:
        return
    why = f"is incomplete: {problem}" if path.is_dir() else problem
    raise error_cls(
        f"training.resume_from_checkpoint: {path.absolute()} {why}; name a complete "
        "checkpoint-<step> folder or remove the key to start fresh. Nothing was run."
    )

"""Canonical pure-stdlib checkpoint integrity validation for resume safety."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from actuator.errors import ActuatorRefusal

__all__ = [
    "checkpoint_problem",
    "is_fsdp_checkpoint",
    "is_torch_archive_whole",
    "random_state_ranks",
    "refuse_unresumable",
    "safetensors_tensors",
    "whole_checkpoint",
]

_TORN = "is cut short or empty"
_ZIP_LOCAL_MAGIC = b"PK\x03\x04"


def is_fsdp_checkpoint(checkpoint: str | Path) -> bool:
    """Return True if ``checkpoint`` contains FSDP model weights or distributed shards."""
    path = Path(checkpoint)
    try:
        if not path.is_dir():
            return False
        if (path / "pytorch_model_fsdp.bin").is_file():
            return True
        for child in path.iterdir():
            name = child.name
            if name.startswith("pytorch_model_fsdp") and (
                child.is_dir()
                or (child.is_file() and "_rank" in name[18:] and name.endswith(".bin"))
            ):
                return True
    except OSError:
        return False
    return False


def random_state_ranks(checkpoint: str | Path) -> list[int]:
    """Return sorted rank numbers ``k`` for ``rng_state_<k>.pth`` files in ``checkpoint``."""
    return sorted(
        int(name[10:-4])
        for name in (child.name for child in Path(checkpoint).glob("rng_state_*.pth"))
        if name[10:-4].isdigit()
    )


def safetensors_tensors(
    path: str | Path, *, longest_header: int | None = 100_000_000
) -> int | None:
    """Return tensor count when safetensors ``path`` is structurally whole, else ``None``."""
    target = Path(path)
    try:
        size = target.stat().st_size
        with target.open("rb") as stream:
            head = stream.read(8)
            if len(head) < 8:
                return None
            length = int.from_bytes(head, "little")
            if not 0 < length <= size - 8 or (
                longest_header is not None and length > longest_header
            ):
                return None
            header = json.loads(stream.read(length))
    except (OSError, ValueError):
        return None
    if not isinstance(header, dict):
        return None
    end = count = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        offsets = entry.get("data_offsets") if isinstance(entry, dict) else None
        if not (
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(type(o) is int for o in offsets)
            and 0 <= offsets[0] <= offsets[1]
        ):
            return None
        end = max(end, offsets[1])
        count = count + 1
    return count if size == 8 + length + end else None


def is_torch_archive_whole(path: str | Path) -> bool:
    """Verify a ``torch.save`` file (zip archive or binary pickle) is structurally intact."""
    target = Path(path)
    try:
        size = target.stat().st_size
        if size < 2:
            return False
        with target.open("rb") as stream:
            magic = stream.read(4)
    except OSError:
        return False
    if magic[0] == 0x80 and 1 <= magic[1] <= 5:
        return True
    if magic != _ZIP_LOCAL_MAGIC:
        return False
    try:
        with zipfile.ZipFile(target, "r") as zf:
            infos = zf.infolist()
            return bool(infos) and all(
                0 <= i.header_offset and i.header_offset + i.compress_size <= size for i in infos
            )
    except (zipfile.BadZipFile, OSError, ValueError):
        return False


def _distributed_whole(folder: Path) -> bool:
    """Verify a PyTorch distributed checkpoint directory ends with a whole pickle ``.metadata``."""
    for name in (".metadata", "__0.metadata"):
        metadata = folder / name
        try:
            size = metadata.stat().st_size
            if size == 0:
                return False
            with metadata.open("rb") as stream:
                stream.seek(size - 1)
                return stream.read(1) == b"."
        except FileNotFoundError:
            continue
        except OSError:
            return False
    return False


def _json_problem(path: Path, *, required: bool = False, non_empty: bool = False) -> str | None:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return f"its {path.name} is missing" if required else None
    except (OSError, ValueError):
        return f"its {path.name} is unreadable"
    return (
        None
        if (isinstance(parsed, dict) and (not non_empty or bool(parsed)))
        else f"its {path.name} is unreadable"
    )


def _saved_problem(path: Path) -> str | None:
    """Validate an existing checkpoint artifact (returns ``None`` when absent or intact)."""
    if path.is_dir():
        return (
            None
            if _distributed_whole(path)
            else (
                f"its {path.name} folder was not saved whole (its .metadata, written "
                "last, is missing or cut short)"
            )
        )
    if not path.is_file():
        return None
    whole = (
        bool(safetensors_tensors(path))
        if path.suffix == ".safetensors"
        else is_torch_archive_whole(path)
    )
    return None if whole else f"its {path.name} {_TORN}"


def _weights_problem(checkpoint: Path, *, fsdp: bool) -> str | None:
    """Validate model/adapter/FSDP weights and reject weightless checkpoint directories."""
    if fsdp:
        fsdp_targets = [
            p
            for p in (
                checkpoint / "pytorch_model_fsdp.bin",
                *sorted(checkpoint.glob("pytorch_model_fsdp*_rank*.bin")),
                *sorted(
                    c
                    for c in checkpoint.iterdir()
                    if c.is_dir() and c.name.startswith("pytorch_model_fsdp")
                ),
            )
            if p.exists()
        ]
        if not fsdp_targets:
            return "its FSDP model weights are missing"
        return next((prob for t in fsdp_targets if (prob := _saved_problem(t)) is not None), None)

    for single in ("model.safetensors", "pytorch_model.bin"):
        if (checkpoint / single).is_file():
            return _saved_problem(checkpoint / single)

    def _has_adapter(folder: Path) -> bool:
        return any(
            (folder / n).is_file() for n in ("adapter_model.safetensors", "adapter_model.bin")
        )

    adapters = [c for c in sorted(checkpoint.iterdir()) if c.is_dir() and _has_adapter(c)]
    adapters = adapters or ([checkpoint] if _has_adapter(checkpoint) else [])
    if adapters:
        for folder in adapters:
            weights = folder / "adapter_model.safetensors"
            if not weights.is_file():
                weights = folder / "adapter_model.bin"
            problem = _json_problem(folder / "adapter_config.json") or _saved_problem(weights)
            if (problem) is not None:
                return (
                    problem.replace("its ", f"its {folder.name}/", 1)
                    if folder != checkpoint
                    else problem
                )
        return None

    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = checkpoint / index_name
        if not index.is_file():
            continue
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if not isinstance(weight_map, dict) or not weight_map:
                return f"its {index_name} names no weight shards"
            shards = sorted({str(name) for name in weight_map.values()})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return f"its {index_name} is unreadable"
        for shard in shards:
            if not (checkpoint / shard).is_file():
                return f"its {index_name} names {shard}, which is missing"
            problem = _saved_problem(checkpoint / shard)
            if problem is not None:
                return problem
        return None

    return "its model or adapter weights are missing"


def _es_checkpoint_problem(checkpoint: Path, es_state_file: Path) -> str | None:
    try:
        es_state = json.loads(es_state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "its es_state.json is unreadable"
    if not isinstance(es_state, dict):
        return "its es_state.json is unreadable"
    es_step = es_state.get("step", es_state.get("global_step"))
    if type(es_step) is not int or es_step < 0:
        return f"its es_state.json records no valid step ({es_step!r})"
    master_paths: list[Path] = []
    master_files = es_state.get("master_weights_files")
    if master_files is not None:
        if not isinstance(master_files, list) or any(
            not isinstance(n, str) or not n for n in master_files
        ):
            return "its es_state.json records invalid master_weights_files"
        for rel_name in master_files:
            rel_path = Path(rel_name)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                return f"its es_state.json records invalid master weight path ({rel_name!r})"
            if not (checkpoint / rel_path).is_file():
                return f"its {rel_name} is missing"
            master_paths.append(checkpoint / rel_path)
    elif (
        isinstance(es_state.get("config"), dict)
        and es_state["config"].get("master_weights") == "fp32_cpu"
    ):
        master_paths = sorted(
            p
            for p in checkpoint.iterdir()
            if p.is_file() and p.name.startswith("es_master_weights")
        )
        if not master_paths:
            return "its es_master_weights file is missing"
    prob = next((p for mp in master_paths if (p := _saved_problem(mp)) is not None), None)
    if (prob) is not None:
        return prob
    return _json_problem(checkpoint / "config.json") or _weights_problem(checkpoint, fsdp=False)


def _graft_problem(checkpoint: Path) -> str | None:
    cfg = checkpoint / "graft_config.json"
    branches = checkpoint / "graft_branches.pt"
    optims = [
        p
        for p in (checkpoint / "split_moment_optimizer.pt", checkpoint / "graft_optim.pt")
        if p.exists()
    ]
    if not (cfg.exists() or branches.exists() or optims):
        return None
    prob = _json_problem(cfg, required=True, non_empty=True)
    if prob is not None:
        return prob
    if not branches.is_file():
        return "its graft_branches.pt is missing"
    return _saved_problem(branches) or next(
        (prob for p in optims if (prob := _saved_problem(p)) is not None), None
    )


def _optimizer_and_state_problem(checkpoint: Path) -> str | None:
    numbered = random_state_ranks(checkpoint)
    targets = (
        checkpoint / "optimizer.pt",
        checkpoint / "optimizer.bin",
        *sorted(checkpoint.glob("optimizer*_rank*.bin")),
        *sorted(c for c in checkpoint.iterdir() if c.is_dir() and "optimizer" in c.name),
        checkpoint / "scheduler.pt",
        checkpoint / "scaler.pt",
        *([checkpoint / f"rng_state_{k}.pth" for k in numbered] or [checkpoint / "rng_state.pth"]),
    )
    return next(
        (prob for t in targets if (prob := _saved_problem(t)) is not None), None
    ) or _graft_problem(checkpoint)


def checkpoint_problem(checkpoint: str | Path) -> str | None:
    """Return a plain-English reason why ``checkpoint`` cannot be resumed, or ``None`` if intact."""
    folder = Path(checkpoint)
    if not folder.exists():
        return "does not exist"
    if not folder.is_dir():
        return "is not a checkpoint folder"
    es_state_file = folder / "es_state.json"
    if es_state_file.is_file():
        return _es_checkpoint_problem(folder, es_state_file)
    try:
        state = json.loads((folder / "trainer_state.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "its trainer_state.json is missing"
    except (OSError, ValueError):
        return "its trainer_state.json is unreadable"
    if not isinstance(state, dict):
        return "its trainer_state.json is unreadable"
    step = state.get("global_step")
    if type(step) is not int or step < 0:
        return f"its trainer_state.json records no valid global_step ({step!r})"
    if state.get("engine") == "mlx":
        adapter = str(state.get("adapter_file") or "adapters.safetensors")
        if not (folder / adapter).is_file():
            return f"its {adapter} is missing"
        if not safetensors_tensors(folder / adapter, longest_header=None):
            return f"its {adapter} {_TORN}"
        return _json_problem(folder / "adapter_config.json", required=True)
    fsdp = is_fsdp_checkpoint(folder)
    return (
        _json_problem(folder / "config.json")
        or _weights_problem(folder, fsdp=fsdp)
        or _optimizer_and_state_problem(folder)
    )


def whole_checkpoint(checkpoint: str | Path) -> bool:
    """Return True iff ``checkpoint`` passes all structural resume integrity checks."""
    return checkpoint_problem(checkpoint) is None


def refuse_unresumable(
    checkpoint: str | Path, *, error_cls: type[Exception] = ActuatorRefusal
) -> None:
    """Refuse a resume checkpoint path that cannot be safely resumed."""
    path = Path(checkpoint)
    if not path.exists():
        why = "does not exist"
    elif not path.is_dir():
        why = "is not a checkpoint folder"
    else:
        problem = checkpoint_problem(path)
        if problem is None:
            return
        else:
            why = f"is incomplete: {problem}"
    raise error_cls(
        f"training.resume_from_checkpoint: {path.absolute()} {why}; name a complete "
        f"checkpoint-<step> folder or remove the key to start fresh. Nothing was run."
    )

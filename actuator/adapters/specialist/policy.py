"""The engine all four specialists share: sealed bundles, the model a bundle belongs to, leak-free
folds, ship-gate rows, a frozen backbone's hidden states, and the small head trained on them.

PyTorch loads only inside the functions that need it, so opening and checking a bundle does not."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.data.rows.splitting import Name, linked
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json
from actuator.io.safe_tree import open_sealed, seal_tree
from actuator.modeling.probes import primary_layer_stack, render_chat
from actuator.recipes.schema import ApplianceRecipe, hub_source

BUNDLE_MANIFEST_SCHEMA = "actuator.specialist-bundle/v1"
BUNDLE_MANIFEST_FILENAME = "bundle_manifest.json"
BUNDLE_FILES = {
    "decision": ("decision_config.json", "decision_head.safetensors"),
    "router": ("router_config.json", "router_head.safetensors"),
    "reward_head": ("reward_head_config.json", "reward_head.safetensors"),
    "cartridge": ("cartridge_config.json", "cartridge.safetensors"),
}
LAYER_NORM_EPS = 1e-5
_TEMPERATURES = sorted({1.0, *(0.05 * 400 ** (i / 120) for i in range(121))})
_COMMIT = re.compile(r"[0-9a-fA-F]{40}")
_CONTEXT_KEYS = ("max_position_embeddings", "n_positions", "seq_length", "max_seq_len")


class SpecialistError(ActuatorRefusal):
    """Base refusal for specialist bundle loading, contract checks, and verification."""


class IntegrityError(SpecialistError):
    """A specialist bundle failed SHA-256 or manifest verification."""

    def __init__(self, message: str, *, facts: Mapping[str, Any] | None = None) -> None:
        super().__init__(message, code="specialist_bundle_integrity_error", facts=facts)


class ContractMismatch(SpecialistError):
    """The caller's schema, candidates, fallback, or model differ from the bundle's."""

    def __init__(
        self,
        message: str,
        *,
        errors: Sequence[str] = (),
        facts: Mapping[str, Any] | None = None,
    ) -> None:
        self.errors = tuple(map(str, errors))
        merged = dict(facts or {})
        if self.errors:
            merged.setdefault("errors", list(self.errors))
        super().__init__(message, code="specialist_contract_mismatch", facts=merged or None)


def clean_str(v: Any) -> str | None:
    return v.strip() if isinstance(v, str) and v.strip() else None


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def positive_int(v: Any) -> int | None:
    return int(v) if is_number(v) and v > 0 and float(v).is_integer() else None


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def canonical_json(v: Any) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def sha256_json(v: Any) -> str:
    return hashlib.sha256(canonical_json(v).encode()).hexdigest()


def is_chat(v: Any) -> bool:
    turns = isinstance(v, (list, tuple)) and bool(v)
    return turns and all(isinstance(m, Mapping) and "role" in m for m in v)


def flatten_text(v: Any) -> str:
    """Plain text of a string, chat turns (``ROLE: text`` lines), or any JSON value."""
    if is_chat(v):
        said = [f"{str(m['role'] or 'user').upper()}: {flatten_text(m.get('content'))}" for m in v]
        return "\n".join(said)
    if isinstance(v, (list, tuple)):
        return "\n".join(filter(None, map(flatten_text, v)))
    if isinstance(v, Mapping):
        return json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)
    return "" if v is None else str(v).strip()


def prompt_key(v: Any) -> str:
    """The text two rows share when they ask the same thing."""
    return " ".join(v.split()) if isinstance(v, str) else canonical_json(v)


def mean(values: Iterable[float], default: float | None = 0.0) -> Any:
    items = list(values)
    return sum(items) / len(items) if items else default


def _spare(groups: Sequence[str]) -> int:
    """How many rows are outside the largest group."""
    return len(groups) - max(Counter(groups).values(), default=0)


# Bundles


def write_bundle_manifest(
    bundle_dir: Path,
    kind: str,
    *,
    eval_report_filename: str | None = "eval_report.json",
    extra: Mapping[str, Any] | None = None,
    **facts: Any,
) -> tuple[Path, str]:
    """Seal a bundle: record each file's SHA-256. Returns the manifest's path and own SHA-256."""
    config_name, weights_name = BUNDLE_FILES[kind]
    record = {
        **(extra or {}),
        **facts,
        "schema": BUNDLE_MANIFEST_SCHEMA,
        "kind": kind,
        "config_file": config_name,
        "head_file": weights_name,
        "eval_report_file": eval_report_filename,
    }
    root = Path(bundle_dir)
    return root / BUNDLE_MANIFEST_FILENAME, seal_tree(root, record, sizes=False)


def verify_bundle_manifest(
    bundle_dir: str | Path, *, expected_kind: str | None = None
) -> dict[str, Any]:
    """The manifest of a bundle whose every listed file is still what was sealed."""
    root = Path(bundle_dir)
    sealed = open_sealed(root, label="specialist bundle")
    mf = sealed.manifest
    if mf:
        kind = mf.get("kind")
        if mf.get("schema") != BUNDLE_MANIFEST_SCHEMA:
            raise IntegrityError(f"Unsupported specialist bundle manifest in {root}.")
        if kind not in BUNDLE_FILES:
            raise IntegrityError(f"Unknown specialist bundle kind {kind!r}.")
        if expected_kind not in (None, kind):
            raise ContractMismatch(
                f"Expected {expected_kind!r} bundle, found {kind!r}.", errors=(f"kind={kind!r}",)
            )
    if sealed.problems:
        raise IntegrityError(sealed.problems[0], facts={"problems": sealed.problems})
    if not {mf.get("config_file"), mf.get("head_file")} <= set(sealed.files):
        raise IntegrityError(f"{BUNDLE_MANIFEST_FILENAME} missing/unlisted bundle files.")
    return {**mf, "manifest_sha256": sealed.sha256}


class Bundle:
    """An opened bundle. ``backbone()`` loads the frozen model on the first call that needs it."""

    kind = ""

    def __init__(self, bundle_dir: str | Path, *, device: str = "auto", verify: bool = True):
        import safetensors.numpy as st_np

        self.bundle_dir = root = Path(bundle_dir)
        self.device = device
        self.manifest: dict[str, Any] = {}
        names = BUNDLE_FILES[self.kind]
        if verify:
            self.manifest = verify_bundle_manifest(root, expected_kind=self.kind)
            names = (self.manifest["config_file"], self.manifest["head_file"])
        self.manifest_sha256 = str(self.manifest.get("manifest_sha256", ""))
        sealed = self.manifest.get("files")

        def read(name: str) -> bytes:
            data = (root / name).read_bytes()
            # Hashed again: a file swapped since the check above must not load.
            if sealed and hashlib.sha256(data).hexdigest() != str(sealed[name]).lower():
                raise IntegrityError(f"{name} changed while the bundle was being opened.")
            return data

        try:
            self.config: dict[str, Any] = json.loads(read(names[0]))
            self.tensors = st_np.load(read(names[1]))
        except Exception as exc:
            raise IntegrityError(f"Unreadable {self.kind} bundle at {root}: {exc}") from None
        if self.config.get("format") != f"{self.kind}_bundle" or not self.config.get("base_model"):
            self.require_contract((f"invalid {names[0]}",), f"{self.kind}_bundle")
        self._backbone: Any = None

    @property
    def base_model(self) -> str:
        return str(self.config["base_model"])

    @property
    def bundle_manifest_sha256(self) -> str:
        return self.manifest_sha256

    def require_contract(self, errs: Sequence[str], label: str) -> None:
        if errs:
            raise ContractMismatch(f"{label} contract mismatch: {'; '.join(errs)}", errors=errs)

    def backbone(self) -> tuple[Any, Any]:
        if self._backbone is None:
            revision = clean_str(self.config.get("base_model_revision"))
            model, tok = load_backbone(
                self.config["base_model"],
                self.device,
                revision=revision,
                layer=self.config.get("layer"),
            )
            # Before 0.5 no head recorded its model's weights, and a reward head took any tokenizer.
            weighed = bool(base_model_fingerprint(self.config))
            held_to = tok if weighed or self.kind != "reward_head" else None
            verify_model_contract(
                self.config, model=model, tokenizer=held_to, check_weights=weighed
            )
            self._backbone = model, tok
        return self._backbone


# Which base model a bundle belongs to


def model_config_dict(source: Any) -> dict[str, Any]:
    """The plain config behind a mapping, a ``config.json``, a model folder, or a loaded model."""
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        path = path if path.name == "config.json" else path / "config.json"
        try:
            found = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise IntegrityError(f"Unreadable/corrupt model config at {path}: {exc}") from None
        return {**found, "_name_or_path": str(path.parent)}
    cfg = getattr(source, "config", source)
    if isinstance(cfg, Mapping):
        return dict(cfg)
    names = ("_commit_hash", "_name_or_path")
    base = cfg.to_dict() if callable(getattr(cfg, "to_dict", None)) else dict(vars(cfg))
    return {**base, **{k: clean_str(getattr(cfg, k, None)) for k in names}}


def canonical_model_arch_fields(source: Any) -> dict[str, Any]:
    """How wide a model's embeddings are, and how long its context is."""
    from actuator.recipes.traits import text_config

    cfg = text_config(model_config_dict(source))
    ctx = next((positive_int(cfg.get(k)) for k in _CONTEXT_KEYS if cfg.get(k)), None)
    found = {"hidden_size": positive_int(cfg.get("hidden_size")), "max_position_embeddings": ctx}
    return {k: v for k, v in found.items() if v is not None}


def compute_tokenizer_fingerprint(tok: Any) -> str:
    get_vocab = getattr(tok, "get_vocab", None)
    vocab = (
        sorted(get_vocab().items(), key=lambda kv: (kv[1], kv[0])) if callable(get_vocab) else []
    )
    facts: dict[str, Any] = {
        "vocab_size": int(getattr(tok, "vocab_size", 0) or 0),
        "eos_token_id": getattr(tok, "eos_token_id", None),
        "bos_token_id": getattr(tok, "bos_token_id", None),
    }
    if vocab:
        lines = "".join(f"{i}:{t}\n" for t, i in vocab)
        facts["vocab_sha256"] = hashlib.sha256(lines.encode()).hexdigest()
    chat_template = getattr(tok, "chat_template", None)
    if isinstance(chat_template, str) and chat_template:
        facts["chat_template_sha256"] = hashlib.sha256(chat_template.encode()).hexdigest()
    return sha256_json(facts)


def is_immutable_commit_sha(rev: str | None) -> bool:
    return bool(_COMMIT.fullmatch(rev or ""))


def extract_hub_snapshot_commit(source: str | Path | None) -> str | None:
    """The commit in a ``.../snapshots/<sha>/...`` Hub cache path."""
    parts = Path(source or "").parts
    after = (sha for name, sha in zip(parts, parts[1:]) if name == "snapshots")
    return next((sha.lower() for sha in after if is_immutable_commit_sha(sha)), None)


def compute_live_model_weights_digest(model: Any, dtype: str | None = "bfloat16") -> str:
    """SHA-256 over a loaded model's parameters: names, shapes, dtypes, and bytes. They are taken in
    ``dtype``, since a processor and a GPU load one model in different ones; ``None`` keeps theirs.
    """
    import torch

    digest = hashlib.sha256(b"actuator-live-weights-v1\x00")
    for name, p in sorted(model.named_parameters()):
        if p.is_meta:
            raise ContractMismatch(f"Parameter {name!r} is on meta device.", errors=(name,))
        p = p.detach().to(getattr(torch, dtype)) if dtype and p.is_floating_point() else p.detach()
        raw = p.contiguous().reshape(-1).view(torch.uint8)
        label = name.encode()
        shape = ",".join(map(str, p.shape))
        head = f"{len(label)}:{shape}:{str(p.dtype).removeprefix('torch.')}:".encode()
        digest.update(head + label + f"\x00{raw.numel()}:".encode())
        for chunk in raw.split(16 * 1024 * 1024):
            digest.update(chunk.cpu().numpy().tobytes())
        digest.update(b"\x00")
    return digest.hexdigest()


def _commit(raw: Mapping[str, Any]) -> str | None:
    return raw.get("_commit_hash") or extract_hub_snapshot_commit(raw.get("_name_or_path"))


def base_model_facts(model: Any, tok: Any) -> dict[str, Any]:
    """What a bundle records about its base model, so that another model is refused later."""
    raw = model_config_dict(model)
    source = str(raw["_name_or_path"])
    facts = {
        "base_model_revision": _commit(raw),
        "base_model_source_id": str(Path(source).resolve()) if Path(source).exists() else source,
        "base_model_live_weights_digest": compute_live_model_weights_digest(model),
        "tokenizer_fingerprint": compute_tokenizer_fingerprint(tok),
        **canonical_model_arch_fields(raw),
    }
    return {**facts, "base_model_fingerprint": base_model_fingerprint(facts)}


def base_model_fingerprint(config: Mapping[str, Any]) -> str | None:
    """One value for the base model a bundle records: its tokenizer, and its commit or, where no
    commit names the weights, their digest."""
    commit = config.get("base_model_revision")
    weights = commit if is_immutable_commit_sha(commit) else None
    weights = weights or config.get("base_model_live_weights_digest")
    tokenizer = config.get("tokenizer_fingerprint")
    return sha256_json([tokenizer, weights]) if tokenizer and weights else None


def verify_model_contract(
    config: Mapping[str, Any],
    *,
    expected_base_model: str | None = None,
    expected_base_model_fingerprint: str | None = None,
    model: Any = None,
    tokenizer: Any = None,
    check_weights: bool = True,
) -> None:
    """Refuse a model (loaded, or its config or folder) or tokenizer the bundle was not made on."""
    errs = []
    known = (config.get("base_model_fingerprint"), base_model_fingerprint(config))
    if known == (None, None) and (config.get("mode") == "rl_expert" or config.get("composed")):
        errs.append("rl_expert/composed bundle missing base_model_fingerprint")
    if expected_base_model not in (None, config["base_model"]):
        errs.append(f"base_model mismatch: expected {expected_base_model!r}")
    if expected_base_model_fingerprint not in (None, *known):
        errs.append("base_model_fingerprint mismatch")
    if tokenizer is not None:
        size = int(getattr(tokenizer, "vocab_size", 0) or 0)
        chat_template = getattr(tokenizer, "chat_template", None)
        old = {
            "vocab_size": size,
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "class": type(tokenizer).__name__,
        }
        ways = [
            compute_tokenizer_fingerprint(tokenizer),
            sha256_json(old),
            sha256_json({**old, "chat_template": chat_template}),
        ]
        if config.get("tokenizer_fingerprint") not in ways:
            errs.append("tokenizer_fingerprint mismatch")
        template = config.get("chat_template_sha256")
        if template is not None:
            turns = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Summarize router contract probe."},
            ]
            probe = render_chat(tokenizer, turns, thinking=False)
            doc = {"chat_template": chat_template, "probe": probe, "vocab_size": size}
            if template != sha256_json(doc):
                errs.append("chat_template_sha256 mismatch")
    if model is not None:
        raw = model_config_dict(model)
        width = config.get("hidden_size")
        found = canonical_model_arch_fields(raw).get("hidden_size", width)
        if found != width:
            errs.append(f"hidden_size mismatch: model={found}, bundle={width}")
        ours = _commit(raw)
        theirs = config.get("base_model_revision")
        theirs = theirs or extract_hub_snapshot_commit(config.get("base_model_source_id"))
        if ours and theirs and ours != theirs:
            errs.append(f"base_model_revision mismatch: {ours!r} != {theirs!r}")
        elif (
            found == width
            and check_weights
            and not (ours == theirs and is_immutable_commit_sha(ours))
        ):
            if not hasattr(model, "named_parameters"):
                errs.append("a model without a commit can only be checked once it is loaded")
            else:
                rec = config.get("base_model_live_weights_digest")
                if not any(
                    compute_live_model_weights_digest(model, w) == rec for w in ("bfloat16", None)
                ):
                    errs.append("live weights digest mismatch")
    if errs:
        kind = str(config["format"]).removesuffix("_bundle").replace("_", " ").capitalize()
        raise ContractMismatch(f"{kind} contract mismatch: {'; '.join(errs)}.", errors=errs)


# Verdicts and calibration


def gate_verdict(
    outcome: str, reason: str, *, strict: bool = False, **fields: Any
) -> dict[str, Any]:
    """One ship-gate row: ``certified``, ``regressed``, ``not_applicable``, ``indeterminate``."""
    unproven = "blocked" if strict else "indeterminate"
    status, verdict = {
        "certified": ("certified", "improved"),
        "regressed": ("blocked" if strict else "regressed", "regressed"),
        "not_applicable": ("not_applicable", "not_evaluated"),
    }.get(outcome, (unproven, "inconclusive"))
    return {
        **fields,
        "status": status,
        "verdict": verdict,
        "certified": outcome == "certified",
        "blocks_export": status == "blocked",
        "reason": reason,
    }


def fit_temperature(loss: Callable[[float], Any]) -> float:
    """The calibration temperature with the lowest finite loss (ties go to the one nearest 1)."""
    scored = [(round(float(loss(t)), 12), abs(t - 1.0), t) for t in _TEMPERATURES]
    return min((s for s in scored if math.isfinite(s[0])), default=(0.0, 0.0, 1.0))[2]


# The frozen backbone


def load_backbone(
    source: str,
    device: str = "auto",
    *,
    revision: str | None = None,
    layer: Any = None,
    dtype: str | None = None,
) -> Any:
    """``(model, tokenizer)``, frozen; ``revision`` is the commit a bundle was trained on. Layers
    after ``layer`` (``auto``: the middle one, at most 12) never reach the device."""
    import torch

    from transformers.utils import cached_file

    from actuator.adapters.loading import LoadSpec, load

    if not Path(source).expanduser().exists():
        source, named = hub_source(source)
        revision = revision or named
        config = cached_file(
            source, "config.json", revision=revision, _raise_exceptions_for_missing_entries=False
        )
        revision = extract_hub_snapshot_commit(config) or revision
    usable = torch.accelerator.current_accelerator(check_available=True) or "cpu"
    dev = torch.device(usable if device == "auto" else device)
    usual = "bfloat16" if dev.type == "cuda" and torch.cuda.is_bf16_supported() else "float32"
    loaded = load(LoadSpec(source, revision=revision, dtype=dtype or usual))
    loaded.model.config._commit_hash = revision
    if layer is not None:
        found = primary_layer_stack(loaded.model)
        if found is None:
            msg = f"No decoder layers found on {type(loaded.model).__name__}."
            raise ContractMismatch(msg, errors=("no decoder layers",))
        stack = found[1]
        keep = min(12, max(1, len(stack) // 2)) if layer == "auto" else int(layer)
        if not 1 <= keep <= len(stack):
            msg = f"Layer {keep} out of range [1, {len(stack)}]."
            raise ContractMismatch(msg, errors=("layer out of range",))
        del stack[keep:]
    return loaded.model.to(dev).eval().requires_grad_(False), loaded.tokenizer


def release_memory() -> None:
    """Return a dropped model's memory; callers delete their own references first."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def tail_logits(model: Any, keep: int, **inputs: Any) -> Any:
    """Logits for at least the last ``keep`` positions (all, where a model cannot take fewer)."""
    try:
        return model(**inputs, use_cache=False, logits_to_keep=keep).logits
    except TypeError:
        return model(**inputs, use_cache=False).logits


def read_states(
    model: Any, prompts: Iterable[Sequence[int]], *, layer: Any = None
) -> Iterator[tuple[Any, Any]]:
    """Per prompt, the last token's hidden state and next-token logits: the state after ``layer``
    when given, else the one the LM head reads."""
    import torch

    seen: list[Any] = []
    if layer is None:
        head = model.get_output_embeddings()
        if head is None:
            msg = f"Backbone {type(model).__name__} exposes no lm_head."
            raise ContractMismatch(msg, errors=("missing lm_head",))
        hook = head.register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
    else:
        hook = layer.register_forward_hook(
            lambda _m, _args, out: seen.append(out[0] if isinstance(out, tuple) else out)
        )
    device = next(model.parameters()).device
    try:
        for ids in prompts:
            with torch.inference_mode():
                logits = tail_logits(model, 1, input_ids=torch.tensor([list(ids)], device=device))
                state = seen.pop()[0, -1].float().cpu()
            yield state, logits[0, -1].float()
    finally:
        hook.remove()


# Heads


def build_head(
    width: int, outputs: int, *, hidden: int = 0, dropout: float = 0.0, init: str = ""
) -> Any:
    """``Linear`` from zero (``hidden=0``), or a LayerNorm MLP. ``init`` adds ``alpha * base``, a
    zero-shot answer the MLP starts from (``residual``) or ignores (``cold``)."""
    import torch
    import torch.nn.functional as F

    if not hidden:
        head = torch.nn.Linear(width, outputs)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        return head

    class _MLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            warm = init == "residual"
            if init:
                self.alpha = torch.nn.Parameter(torch.full((1,), float(warm)), requires_grad=warm)
            self.norm = torch.nn.LayerNorm(width, eps=LAYER_NORM_EPS)
            self.fc1 = torch.nn.Linear(width, hidden)
            self.drop = torch.nn.Dropout(dropout)
            self.fc2 = torch.nn.Linear(hidden, outputs)
            if warm:
                torch.nn.init.zeros_(self.fc2.weight)
                torch.nn.init.zeros_(self.fc2.bias)

        def forward(self, h: Any, base: Any = None) -> Any:
            out = self.fc2(self.drop(F.gelu(self.fc1(self.norm(h)))))
            return out if base is None else self.alpha * base + out

    return _MLP()


def open_head(tensors: Mapping[str, Any], prefix: str = "") -> Any:
    """The saved head, rebuilt on the CPU."""
    import torch

    state = {k[len(prefix) :]: torch.tensor(v) for k, v in tensors.items() if k.startswith(prefix)}
    if "fc1.weight" in state:
        hidden, width = state["fc1.weight"].shape
        init = "cold" if "alpha" in state else ""
        head = build_head(width, len(state["fc2.bias"]), hidden=hidden, init=init)
    else:
        head = build_head(state["weight"].shape[-1], 1)
    head.load_state_dict(state)
    return head.eval()


def finite(scores: Any, what: str) -> Any:
    """``scores``, unless a broken head or base model made them NaN: no answer can come of those."""
    if not scores.isfinite().all():
        raise ArithmeticError(f"{what} gave scores that are not finite numbers.")
    return scores


class Run:
    """One specialist training run: the recipe's settings, its folds, and its bundle."""

    def __init__(self, recipe: ApplianceRecipe, output_dir: Path, eval_mode: str) -> None:
        self.kind = recipe.transform.kind
        self.cfg = recipe.settings
        self.model_id = recipe.model
        self.seed = recipe.run.seed
        self.device = self.cfg["device"] or "auto"
        self.strict = recipe.eval.strict_gate
        self.output_dir = Path(output_dir)
        self.judged = eval_mode != "none"
        self.folds: dict[str, list[int]] = {}
        self.split_note: str | None = None
        self.base: dict[str, Any] = {}
        self.started = time.perf_counter()

    def split(
        self, names: Iterable[Sequence[Name]], eligible: Sequence[bool] | None = None
    ) -> list[str]:
        """Deal rows into train/select/report so that no two of them share a name across folds;
        returns each row's group. Where that leaves too little to report on, sessions may be split."""
        from actuator.cli._render import labelled

        names = list(names)
        groups = linked(names)
        if self.judged and _spare(groups) < self.cfg.get("report_fraction", 0.0) * len(groups):
            loose = linked([n for n in own if n[0] != "session_id"] for own in names)
            if _spare(loose) > _spare(groups):
                groups = loose
                self.split_note = (
                    "The rows come from too few separate sessions to hold whole ones back, so rows "
                    "of one session are in both parts and the score may be too good."
                )
                print("\n".join(labelled("Note", [self.split_note])), flush=True)
        self._deal(groups, eligible)
        return groups

    def _deal(self, groups: Sequence[str], eligible: Sequence[bool] | None) -> None:
        """Whole groups into the folds. One with an ineligible row, or with most of the rows, only
        trains."""
        ok: dict[str, bool] = {}
        for i, key in enumerate(groups):
            ok[key] = ok.get(key, True) and (eligible is None or bool(eligible[i]))
        size = Counter(groups)
        pool = sorted(k for k, v in ok.items() if v and 2 * size[k] <= len(groups))
        random.Random(self.seed).shuffle(pool)
        total = len(pool)
        room = total - (total == len(ok))
        shares = {
            "report": self.cfg.get("report_fraction", 0.0),
            "select": self.cfg.get("select_fraction", 0.0),
        }
        fold: dict[str, str] = {}
        for name, share in shares.items() if self.judged else ():
            take = min(room, max(round(total * share), int(share > 0)))
            fold.update((pool.pop(0), name) for _ in range(take))
            room -= take
        self.folds = {"train": [], "select": [], "report": []}
        for i, key in enumerate(groups):
            self.folds[fold.get(key, "train")].append(i)

    @property
    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.folds.items()}

    @contextlib.contextmanager
    def backbone(self) -> Iterator[tuple[Any, Any]]:
        model, tok = load_backbone(
            self.model_id, self.device, layer=self.cfg.get("layer"), dtype=self.cfg["dtype"]
        )
        self.base = base_model_facts(model, tok)
        try:
            yield model, tok
        finally:
            del model
            release_memory()

    def train_head(
        self,
        x: Any,
        loss: Callable[[Any, Any], Any],
        *,
        outputs: int,
        lrs: Sequence[float],
        inits: Sequence[str] = ("",),
        base: Any = None,
        epochs: int | None = None,
        calibrate: Callable[[Any, Any], Any] | None = None,
    ) -> dict[str, Any]:
        """Fit a head on hidden states ``x`` with AdamW over ``inits`` x ``lrs``, keep the state
        with the lowest select-fold loss, and calibrate its temperature there.

        ``loss(logits, rows)`` scores those rows. Without a select fold, the first setting trains
        to its last epoch, uncalibrated."""
        import torch

        cfg = self.cfg
        train = torch.tensor(self.folds["train"], device=x.device)
        select = torch.tensor(self.folds["select"], device=x.device)
        tuned = len(select) > 0
        epochs = epochs or (80 if len(train) <= 200 else 50)
        batch = cfg.get("per_device_train_batch_size") or 64
        settings = [{"init": init, "lr": float(lr)} for init in inits for lr in lrs]
        best: dict[str, Any] = {"select_loss": math.inf, "steps": 0, "sweep": []}

        def score(head: Any, rows: Any) -> Any:
            return loss(head(x[rows]) if base is None else head(x[rows], base[rows]), rows)

        for setting in settings if tuned else settings[:1]:
            torch.manual_seed(self.seed)
            head = build_head(
                x.shape[1],
                outputs,
                hidden=cfg.get("hidden_dim", 0),
                dropout=cfg.get("dropout", 0.0),
                init=setting["init"],
            ).to(x.device)
            live = [p for p in head.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(
                live, lr=setting["lr"], weight_decay=cfg.get("weight_decay", 1e-2)
            )
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            order = torch.Generator().manual_seed(self.seed)
            lowest = math.inf
            stale = 0
            for epoch in range(epochs + 1):
                if epoch:
                    head.train()
                    for part in torch.randperm(len(train), generator=order).split(batch):
                        opt.zero_grad(set_to_none=True)
                        score(head, train[part.to(x.device)]).backward()
                        torch.nn.utils.clip_grad_norm_(live, 1.0)
                        opt.step()
                        best["steps"] += 1
                    cosine.step()
                head.eval()
                with torch.no_grad():
                    # Without a select fold the latest epoch always counts as the best.
                    now = float(score(head, select)) if tuned else -float(epoch)
                    if "state" not in best or now < best["select_loss"]:
                        state = {k: v.clone() for k, v in head.state_dict().items()}
                        best.update(select_loss=now, state=state, best_epoch=epoch, **setting)
                stale = 0 if now < lowest - 1e-5 else stale + 1
                lowest = min(lowest, now)
                if stale >= 12:
                    break
            best["sweep"].append(
                {**setting, "epochs_run": epoch, "best_select_loss": lowest if tuned else None}
            )
        head = build_head(
            x.shape[1], outputs, hidden=cfg.get("hidden_dim", 0), init=best["init"]
        ).to(x.device)
        head.load_state_dict(best.pop("state"))
        head.eval()
        with torch.no_grad():
            logits = (head(x) if base is None else head(x, base)).double()
            best["train_loss"] = float(loss(logits[train], train))
            fit = calibrate or loss
            best["temperature"] = (
                fit_temperature(lambda t: fit(logits[select] / t, select)) if tuned else 1.0
            )
        if not tuned or math.isnan(best["select_loss"]):
            best["select_loss"] = None
        return {**best, "tensors": head.state_dict(), "logits": logits, "calibrated": tuned}

    def finish(
        self,
        tensors: Mapping[str, Any],
        *,
        facts: Mapping[str, Any],
        config: Mapping[str, Any],
        report: Mapping[str, Any],
        steps: int,
        train_loss: float,
        gate: dict[str, Any] | None = None,
        heldout: tuple[str, Sequence[float], Sequence[float]] | None = None,
    ) -> Any:
        """Write and seal the bundle. ``facts`` (what kind of head this is) go in every file;
        ``heldout`` is a metric with its values before and after training."""
        import numpy as np
        import safetensors.numpy as st_np

        from actuator.adapters.specialist import SpecialistRunResult
        from actuator.eval.heldout import HeldoutScore

        out = self.output_dir
        out.mkdir(parents=True, exist_ok=True)
        config_name, weights_name = BUNDLE_FILES[self.kind]
        arrays = {
            k: np.ascontiguousarray(v.detach().float().cpu().numpy()) for k, v in tensors.items()
        }
        st_np.save_file(arrays, str(out / weights_name))
        split_sha = sha256_json({"seed": self.seed, "counts": self.counts, "indices": self.folds})
        base = {k: v for k, v in self.base.items() if v is not None}
        told = {"kind": self.kind, "base_model": self.model_id, "split": self.counts, **facts}
        if self.split_note:
            told["split_note"] = self.split_note
            gate = gate and {**gate, "reason": f"{gate['reason']} {self.split_note}"}
        head = {"format": f"{self.kind}_bundle", "format_version": 1, "base_model": self.model_id}
        full_report = {**told, "split_manifest_sha256": split_sha, **report}
        if gate:
            full_report["ship_gate"] = gate
        for name, doc in (
            (config_name, {**head, "head_file": weights_name, **base, **facts, **config}),
            ("eval_report.json", full_report),
        ):
            atomic_write_json(out / name, doc, sort_keys=True, mode=0o644)
        _, sha = write_bundle_manifest(
            out,
            self.kind,
            base_model=self.model_id,
            split_manifest_sha256=split_sha,
            extra={**base, **facts},
        )
        metric, before, after = heldout or ("", (), ())
        summary = {
            **told,
            "method": self.kind,
            "steps_completed": steps,
            "train_loss": train_loss,
            "elapsed_seconds": round(time.perf_counter() - self.started, 3),
            "bundle_manifest_sha256": sha,
        }
        return SpecialistRunResult(
            kind=self.kind,
            artifact_kind=f"{self.kind}_bundle",
            bundle_dir=out,
            bundle_manifest_sha256=sha,
            steps_completed=steps,
            train_loss=train_loss,
            baseline_heldout=HeldoutScore(metric, tuple(before)) if before else None,
            trained_heldout=HeldoutScore(metric, tuple(after)) if after else None,
            eval_report=full_report,
            training_summary=summary,
            ship_gate_summary=gate,
        )

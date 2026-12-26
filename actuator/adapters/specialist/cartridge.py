"""The ``cartridge`` specialist: a short trained prefix of input embeddings for a frozen model.

``mode: context`` distills one long document into the prefix. ``mode: rl_expert`` distills a
teacher's answers into a prefix that still works beside other prefixes (CSPD, arXiv:2611.27376)."""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import logging
import math
import random
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.specialist import policy as pol
from actuator.adapters.specialist.policy import ContractMismatch, IntegrityError
from actuator.data.jsonl import read_records
from actuator.data.rows.splitting import linked, names_of
from actuator.errors import ActuatorRefusal
from actuator.eval.heldout import group_of
from actuator.eval.stats import ALPHA, mcnemar_exact, sign_counts
from actuator.io.atomic import atomic_write_jsonl
from actuator.modeling.probes import render_chat

log = logging.getLogger(__name__)

CARTRIDGE_ARTIFACT_KIND = "cartridge_bundle"
CARTRIDGE_KIND = "prefix_soft_prompt"
CARTRIDGE_CONFIG_FILENAME = "cartridge_config.json"
CARTRIDGE_WEIGHTS_FILENAME = "cartridge.safetensors"
CARTRIDGE_SUPPORTED_OUTPUTS = (
    CARTRIDGE_WEIGHTS_FILENAME,
    CARTRIDGE_CONFIG_FILENAME,
    "eval_report.json",
    pol.BUNDLE_MANIFEST_FILENAME,
    "load_cartridge_prefix",
    "hf_inputs_embeds",
)
CARTRIDGE_UNSUPPORTED_TARGETS = (
    "gguf",
    "lora-gguf",
    "ollama",
    "mlx",
    "vllm",
    "torchao",
    "merged",
    "adapter",
)
_ANSWERS = ("completion", "response", "answer", "target", "output")
_SENTINEL = "ACTUATOR_SYSTEM_START_SENTINEL_7F3A9C"

# ``actuator.compress.soft_prompt`` reads these here.
_extract_hub_snapshot_commit = pol.extract_hub_snapshot_commit
_is_immutable_commit_sha = pol.is_immutable_commit_sha
canonical_model_arch_fields = pol.canonical_model_arch_fields


def _same_unpinned_model_source(a: str, b: str) -> bool:
    """Whether two names mean one model: equal, one folder, or a Hub id and its cache folder."""
    a = a.strip().rstrip("/")
    b = b.strip().rstrip("/")
    here = Path(a).expanduser()
    there = Path(b).expanduser()
    if a == b or (here.exists() and there.exists()):
        return bool(a) and here.resolve() == there.resolve()
    return any(
        "/" in repo and f"models--{repo.split('@')[0].replace('/', '--')}" in folder.parts
        for repo, folder in ((a, there), (b, here))
    )


def unsupported_cartridge_export_targets(*formats: Any, ollama: bool = False) -> list[str]:
    bundled = ("", "bundle", "cartridge_bundle", "cartridge-bundle", "passthrough")
    asked = [str(f).strip().lower() for f in formats if f is not None]
    bad = [f for f in asked if f not in bundled]
    return list(dict.fromkeys((["ollama"] if ollama else []) + bad))


# Using a bundle


def write_cartridge_bundle_manifest(
    bundle_dir: Path, *, extra: Mapping[str, Any] | None = None, **facts: Any
) -> tuple[Path, str]:
    return pol.write_bundle_manifest(
        bundle_dir, "cartridge", extra={"cartridge_kind": CARTRIDGE_KIND, **(extra or {})}, **facts
    )


def verify_cartridge_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    return pol.verify_bundle_manifest(bundle_dir, expected_kind="cartridge")


def _system_header_ids(tok: Any) -> list[int] | None:
    """The tokens a chat template puts before the system message, when that header is fixed."""
    from jinja2 import TemplateError

    if not getattr(tok, "chat_template", None):
        return None
    turns = [{"role": "system", "content": _SENTINEL}, {"role": "user", "content": "x"}]
    try:
        text = render_chat(tok, turns, add_generation_prompt=False)
    except (TemplateError, TypeError, ValueError) as exc:
        log.debug("chat template takes no system message: %s", exc)
        return None
    header, found, _ = text.partition(_SENTINEL)
    return list(tok.encode(header, add_special_tokens=False)) or None if found else None


def _bos_id(tok: Any, model: Any, config: Mapping[str, Any] | None = None) -> int | None:
    cfg = getattr(model, "config", None)
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    vals = (
        (config or {}).get("bos_token_id"),
        getattr(tok, "bos_token_id", None),
        getattr(cfg, "bos_token_id", None),
    )
    return next((b for b in vals if isinstance(b, int)), None)


def _insert_index(
    ids: Sequence[int],
    mask: Sequence[int] | None,
    position: str,
    header: Sequence[int] | None,
    bos: int | None,
) -> int:
    """Where the prefix goes: after left padding, and for ``system_start`` after its header."""
    start = next((i for i, m in enumerate(mask or ()) if m), 0)
    if position != "system_start":
        return start
    header = list(header or ())
    for lead in (header, header[1:] if header[:1] == [bos] else []):
        if lead and list(ids[start : start + len(lead)]) == lead:
            return start + len(lead)
    return start + (bos is not None and list(ids[start : start + 1]) == [bos])


class CartridgePrefix(pol.Bundle):
    """An opened cartridge bundle, ready to splice into a model's input embeddings."""

    kind = "cartridge"

    def __init__(self, bundle_dir: str | Path, *, verify: bool = True) -> None:
        super().__init__(bundle_dir, verify=verify)
        cfg = self.config
        if cfg.get("cartridge_kind") != CARTRIDGE_KIND:
            self.require_contract((f"cartridge_kind={cfg.get('cartridge_kind')!r}",), "Cartridge")
        self.base_model_fingerprint = pol.clean_str(
            cfg.get("base_model_fingerprint")
        ) or pol.base_model_fingerprint(cfg)
        self.mode = cfg.get("mode") or "context"
        usual = "system_start" if self.mode == "rl_expert" else "prepend"
        self.insert_position = cfg.get("insert_position") or usual
        self.max_position_embeddings = pol.canonical_model_arch_fields(cfg).get(
            "max_position_embeddings"
        )
        self.num_prefix_tokens = cfg.get("num_prefix_tokens")
        self.hidden_size = cfg.get("hidden_size")
        self.prefix_embeddings = self.tensors.get("prefix_embeddings")
        shape = (self.num_prefix_tokens, self.hidden_size)
        if self.prefix_embeddings is None or self.prefix_embeddings.shape != shape:
            raise IntegrityError(
                f"{CARTRIDGE_WEIGHTS_FILENAME} has no 'prefix_embeddings' of {shape}."
            )
        self._verified: Any = weakref.WeakSet()

    def as_torch_tensor(self, *, dtype: Any = None, device: Any = None) -> Any:
        import torch

        return torch.as_tensor(self.prefix_embeddings).to(device=device, dtype=dtype)

    def _remember(self, *objs: Any) -> None:
        for obj in objs:
            if obj is not None:
                with contextlib.suppress(TypeError):
                    self._verified.add(obj)

    def verify_against_model(
        self,
        model_or_config: Any,
        *,
        tokenizer: Any = None,
        expected_base_model_fingerprint: str | None = None,
        verify_contract: bool = True,
    ) -> None:
        """Fail closed with :class:`ContractMismatch` if ``model_or_config`` violates the bundle."""
        if hasattr(model_or_config, "get_input_embeddings"):
            emb = model_or_config.get_input_embeddings()
            if emb is not None and hasattr(emb, "weight"):
                width = int(emb.weight.shape[-1])
                if width != self.hidden_size:
                    raise ContractMismatch(
                        f"Cartridge hidden_size ({self.hidden_size}) != model ({width}).",
                        errors=(f"hidden_size mismatch: model={width}",),
                    )
        pol.verify_model_contract(
            self.config,
            expected_base_model_fingerprint=expected_base_model_fingerprint,
            model=model_or_config,
            tokenizer=tokenizer,
            check_weights=verify_contract,
        )
        if (
            verify_contract
            and expected_base_model_fingerprint is None
            and not isinstance(model_or_config, (Mapping, str, Path))
        ):
            self._remember(model_or_config, tokenizer)

    def _verify_live(self, model: Any, tokenizer: Any) -> None:
        """Check the model and tokenizer once each; hashing unpinned weights takes seconds."""
        given = [obj for obj in (model, tokenizer) if obj is not None]
        if any(obj not in self._verified for obj in given):
            # A context bundle from before fingerprints can only be matched on its tokenizer.
            named = bool(self.base_model_fingerprint or self.mode != "context")
            self.verify_against_model(model, tokenizer=tokenizer, verify_contract=named)
            if not named:
                self._remember(*given)

    def prepare_inputs_embeds(
        self,
        model: Any,
        input_ids: Any,
        attention_mask: Any = None,
        *,
        tokenizer: Any = None,
        verify_model: bool = True,
        return_position_ids: bool = False,
    ) -> tuple[Any, ...]:
        """``(inputs_embeds, attention_mask[, position_ids])`` with the prefix in place."""
        import torch

        if verify_model:
            self._verify_live(model, tokenizer)
        embeds = model.get_input_embeddings()(input_ids)
        mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
        mask = mask.to(embeds.device)
        prefix = self.as_torch_tensor(dtype=embeds.dtype, device=embeds.device)
        shown = mask.new_ones(len(prefix))
        header = self.config.get("system_header_token_ids")
        header = header or (_system_header_ids(tokenizer) if tokenizer else None)
        bos = _bos_id(tokenizer, model, self.config)
        rows = []
        masks = []
        for ids, row, row_mask in zip(input_ids.tolist(), embeds, mask, strict=True):
            at = _insert_index(ids, row_mask.tolist(), self.insert_position, header, bos)
            rows.append(torch.cat([row[:at], prefix, row[at:]]))
            masks.append(torch.cat([row_mask[:at], shown, row_mask[at:]]))
        out_mask = torch.stack(masks)
        if not return_position_ids:
            return torch.stack(rows), out_mask
        return torch.stack(rows), out_mask, (out_mask.long().cumsum(-1) - 1).clamp_min(0)


def load_cartridge_prefix(
    bundle_dir: str | Path,
    *,
    expected_base_model: str | None = None,
    expected_base_model_fingerprint: str | None = None,
    model: Any = None,
    model_config: Mapping[str, Any] | Path | str | None = None,
    tokenizer: Any = None,
    verify: bool = True,
    verify_contract: bool = True,
    as_torch: bool = False,
) -> CartridgePrefix:
    """Open a cartridge bundle, checking its files and that it fits the given model."""
    opened = CartridgePrefix(bundle_dir, verify=verify)
    if as_torch:
        opened.prefix_embeddings = opened.as_torch_tensor()
    pol.verify_model_contract(
        opened.config,
        expected_base_model=expected_base_model,
        expected_base_model_fingerprint=expected_base_model_fingerprint,
        model=model_config if model is None else model,
        tokenizer=tokenizer,
        check_weights=verify_contract,
    )
    if model is not None and verify_contract:
        opened._remember(model, tokenizer)
    return opened


# Rows


def _turns(raw: Any) -> list[dict[str, str]]:
    kept = [t for t in raw or () if isinstance(t, Mapping)]
    clean = [
        {
            "role": str(t.get("role") or "user").strip().lower(),
            "content": str(t.get("content") or "").strip(),
        }
        for t in kept
    ]
    return [t for t in clean if t["content"]]


def normalize_cartridge_rows(
    rows: Sequence[Mapping[str, Any]], *, allow_missing_target: bool = False
) -> list[dict[str, Any]]:
    """Rows as ``{turns, prompt, target, split_key, session_id}``."""
    out = []
    for row in rows:
        turns = _turns(row.get("messages"))
        target = next((str(row[k]).strip() for k in _ANSWERS if row.get(k) is not None), "")
        prompt = str(row.get("prompt") or row.get("question") or "").strip()
        if turns:
            ends = [i for i, t in enumerate(turns) if t["role"] == "assistant"]
            closed = bool(ends) and (not allow_missing_target or ends[-1] == len(turns) - 1)
            target = turns[ends[-1]]["content"] if closed else ""
            turns = turns[: ends[-1]] if closed else turns
            prompt = pol.flatten_text(turns)
        else:
            turns = _turns(row.get("prompt_messages"))
            prompt = prompt or pol.flatten_text(turns)
            turns = turns or _turns([{"role": "user", "content": prompt}])
            if row.get("system") and turns[:1] and turns[0]["role"] != "system":
                turns = _turns([{"role": "system", "content": row["system"]}]) + turns
        target = target if prompt or target else str(row.get("text") or "").strip()
        if target or (allow_missing_target and prompt):
            key = group_of(row, "group_id") or group_of(row, "split_key")
            key = key or pol.prompt_key(prompt or target)
            item = {"turns": turns, "prompt": prompt, "target": target, "split_key": key}
            out.append({**item, "session_id": group_of(row, "session_id")})
    if not out:
        raise ActuatorRefusal(
            "The cartridge's data has no usable rows: each needs `prompt` and `completion`, "
            "`messages`, or `text`."
        )
    return out


def _prompt_id(row: Mapping[str, Any]) -> str:
    turns = [{**t, "content": " ".join(t["content"].split())} for t in row["turns"]]
    return pol.canonical_json(turns) if turns else row["split_key"]


# Teacher answers


def _ask_teacher(rows: list[dict[str, Any]], run: pol.Run, cache: Path) -> None:
    """Fill unanswered rows from ``teacher_model`` and keep every answer in ``cache``."""
    import torch

    from actuator.adapters.inference.transformers import GenSpec, generate

    cfg = run.cfg
    torch.manual_seed(run.seed)
    model, tok = pol.load_backbone(cfg["teacher_model"], run.device)
    if len(tok) > model.get_input_embeddings().weight.shape[0]:
        raise ActuatorRefusal(
            f"Teacher tokenizer vocab ({len(tok)}) > model vocab_size.", code="contract_mismatch"
        )
    sampling = {"do_sample": True, "temperature": cfg["temperature"]}
    options = sampling if cfg["temperature"] > 1e-6 else {"do_sample": False}
    spec = GenSpec(
        cfg["max_completion_tokens"], batch=cfg["per_device_train_batch_size"], options=options
    )
    unanswered = [r for r in rows if not r["target"]]
    prompts = [_prompt_ids(tok, r, cfg) for r in unanswered]
    for row, reply in zip(unanswered, generate(model, tok, prompts, spec), strict=True):
        row["target"] = reply.text.strip()
    del model
    pol.release_memory()
    cache.parent.mkdir(parents=True, exist_ok=True)
    kept = [{"prompt_messages": r["turns"], "completion": r["target"], **r} for r in rows]
    atomic_write_jsonl(cache, kept)
    if any(not r["target"] for r in rows):
        raise ActuatorRefusal(
            "Teacher produced empty completion(s).", code="empty_teacher_completion"
        )


def _answered(rows: Sequence[Mapping[str, Any]], run: pol.Run, cache: Path) -> list[dict[str, Any]]:
    """Rows that all have an answer: their own, then a cached one, then the teacher's."""
    teacher = bool(run.cfg["teacher_model"])
    path = run.cfg["teacher_completions_path"]
    cached: list[dict[str, Any]] = []
    if path:
        p = Path(path).expanduser()
        if not p.is_file():
            raise ActuatorRefusal(f"teacher_completions_path does not exist: {p}")
        cached = normalize_cartridge_rows([r for r in read_records(p) if isinstance(r, Mapping)])
    if not rows:
        return cached or normalize_cartridge_rows(rows)
    usable = normalize_cartridge_rows(rows, allow_missing_target=teacher or bool(cached))
    pool: dict[tuple[str, str], list[str]] = {}
    for r in cached:
        pool.setdefault((r["split_key"], _prompt_id(r)), []).append(r["target"])
    mine = [(r, pool.get((r["split_key"], _prompt_id(r)), [])) for r in usable]
    for r, answers in mine:
        if r["target"] in answers:
            answers.remove(r["target"])
    for r, answers in mine:
        if not r["target"] and answers:
            r["target"] = answers.pop(0)
    missing = sum(not r["target"] for r in usable)
    if missing and not teacher:
        raise ActuatorRefusal(
            f"teacher_completions_path missing {missing}/{len(usable)} targets.",
            code="missing_teacher_completion",
        )
    if missing:
        _ask_teacher(usable, run, cache)
    return usable


def _prompt_ids(tok: Any, row: Mapping[str, Any], cfg: Mapping[str, Any]) -> list[int]:
    turns = row["turns"]
    if cfg["system_prompt"] and not any(t["role"] == "system" for t in turns):
        turns = [{"role": "system", "content": cfg["system_prompt"]}, *turns]
    if not row["turns"]:
        raise ActuatorRefusal(
            "mode: rl_expert requires non-empty prompts.", code="invalid_argument"
        )
    return list(render_chat(tok, turns, tokenize=True, thinking=cfg["enable_thinking"]))


# Training


@dataclass
class _Example:
    ask: list[int]
    answer: list[int]
    at: int = 0
    """Where in ``ask`` the prefix goes."""
    taught: Any = None
    """With a document, the model's own top-k answer when it can read the document."""


class _PrefixTrainer:
    """The frozen model, the prefix being trained, and the rows it learns from.

    With a ``document`` the prefix must make the model answer as it does when it reads the
    document (top-k KL). Without one it must give the rows' answers (length-normalized NLL),
    often with other rows' text beside it, so that prefixes trained apart work together."""

    def __init__(
        self, model: Any, tok: Any, run: pol.Run, rows: Sequence[Any], groups: Sequence[str]
    ) -> None:
        self.model = model
        self.tok = tok
        self.cfg = cfg = run.cfg
        self.embed = model.get_input_embeddings()
        self.device = self.embed.weight.device
        self.size = cfg["num_prefix_tokens"]
        self.max_len = cfg["max_length"]
        self.rng = random.Random(run.seed)
        self.document = list(tok.encode(cfg.get("document") or "", add_special_tokens=False))
        self.examples = [self._encode(row, run.base) for row in rows]
        self.train = run.folds["train"]
        self.groups = groups
        self.borrowed_rows = 0
        self.metric = "top_k_kl" if self.document else "length_normalized_nll"
        self.prefix = self._start()

    def _encode(self, row: Mapping[str, Any], base: Mapping[str, Any]) -> _Example:
        answer = list(self.tok.encode(row["target"], add_special_tokens=False))
        if self.document:
            room = max(2, self.max_len - self.size)
            text = f"{row['prompt']}\n" if row["prompt"] else ""
            ask = list(self.tok.encode(text, add_special_tokens=False))[: room - 1]
            return _Example(ask, (answer or self.document[:1])[: room - len(ask)])
        ask = _prompt_ids(self.tok, row, self.cfg)
        eos = self.tok.eos_token_id
        answer += [eos] if eos is not None and answer[-1:] != [eos] else []
        where = (base.get("system_header_token_ids"), base.get("bos_token_id"))
        at = _insert_index(ask, None, self.cfg["insert_position"], *where)
        return _Example(ask, answer or [0], at)

    def _start(self) -> Any:
        """A trainable copy of real tokens' embeddings: the document's, or random prompt words."""
        import torch

        ids = [self.document[i % len(self.document)] for i in range(self.size) if self.document]
        if not ids:
            words = [t for i in self.train for t in self._borrowable(i)]
            ids = self.rng.choices(words, k=self.size)
        with torch.no_grad():
            start = self.embed(torch.tensor(ids, device=self.device))
        return torch.nn.Parameter(start.detach().float().clone())

    def _borrowable(self, i: int) -> list[int]:
        ex = self.examples[i]
        return ex.ask[ex.at :] or ex.ask

    def _neighbours(self, i: int) -> tuple[list[int], list[int]]:
        """Other groups' prompt text for before and after the prefix, as another expert's prefix
        would stand there."""
        cfg = self.cfg
        room = self.max_len - self.size - max(2, self.examples[i].at + 1)
        room = min(cfg["prefix_robust_max_tokens"], room)
        others = [j for j in self.train if self.groups[j] != self.groups[i]]
        if room < 1 or not others or self.rng.random() >= cfg["prefix_robust_prob"]:
            return [], []
        length = self.rng.randint(1, room)
        text: list[int] = []
        while len(text) < length:
            text += self._borrowable(self.rng.choice(others))
        self.borrowed_rows += 1
        cut = self.rng.choices((length, 0, self.rng.randint(1, length)), (4, 4, 2))[0]
        return text[:cut], text[cut:length]

    def answer_logits(self, rows: Sequence[Any], *, use_prefix: bool) -> list[Any]:
        """Each row's logits at the positions that predict its answer; a row is ``(ids before the
        prefix, ids after it, answer length)``."""
        import torch
        from torch.nn.utils.rnn import pad_sequence

        parts = [torch.tensor([*pre, *post], device=self.device) for pre, post, _ in rows]
        if use_prefix:
            prefix = self.prefix.to(self.embed.weight.dtype)
            cuts = [len(pre) for pre, _, _ in rows]
            embeds = [self.embed(part) for part in parts]
            parts = [torch.cat([e[:c], prefix, e[c:]]) for e, c in zip(embeds, cuts, strict=True)]
        sizes = [len(part) for part in parts]
        longest = max(sizes)
        batch = pad_sequence(parts, batch_first=True)
        call = {"inputs_embeds" if use_prefix else "input_ids": batch}
        if min(sizes) < longest:
            positions = torch.arange(longest, device=self.device)
            ends = torch.tensor(sizes, device=self.device)
            call["attention_mask"] = (positions < ends[:, None]).long()
        spans = [
            (max(0, size - row[2] - 1), max(1, size - 1))
            for size, row in zip(sizes, rows, strict=True)
        ]
        logits = pol.tail_logits(self.model, longest - min(a for a, _ in spans), **call)
        cut = longest - logits.shape[1]
        return [logits[i, a - cut : b - cut].float() for i, (a, b) in enumerate(spans)]

    def _teach(self, example: _Example) -> Any:
        import torch

        if example.taught is None:
            row = [*example.ask, *example.answer]
            shown = self.document[: max(1, self.max_len - len(row))]
            with torch.no_grad():
                whole = ([*shown, *row], [], len(example.answer))
                logits = self.answer_logits([whole], use_prefix=False)[0]
                top = (logits / self.cfg["temperature"]).topk(
                    min(self.cfg["top_k"], logits.shape[-1])
                )
            example.taught = (top.values.log_softmax(-1), top.indices)
        return example.taught

    def losses(self, picked: Sequence[int], *, use_prefix: bool = True, train: bool = True) -> Any:
        import torch
        import torch.nn.functional as F

        rows = []
        for i in picked:
            ex = self.examples[i]
            around = self._neighbours(i) if train and not self.document else ([], [])
            before, after = around
            room = self.max_len - self.size - len(before) - len(after)
            if room < 2 or ex.at >= room:
                raise ActuatorRefusal(
                    f"Infeasible causal span (budget={room}, ins={ex.at}).",
                    code="context_budget_exceeded",
                )
            ask = ex.ask[: room - 1]
            answer = ex.answer[: room - len(ask)]
            rows.append(([*ask[: ex.at], *before], [*after, *ask[ex.at :], *answer], len(answer)))
        out = []
        for i, row, said in zip(
            picked, rows, self.answer_logits(rows, use_prefix=use_prefix), strict=True
        ):
            if not self.document:
                want = torch.tensor(row[1][-len(said) :], device=self.device)
                out.append(F.cross_entropy(said, want))
                continue
            log_p, words = (part[-len(said) :] for part in self._teach(self.examples[i]))
            said = (said[-len(log_p) :] / self.cfg["temperature"]).gather(-1, words)
            gap = log_p.exp() * (log_p - said.log_softmax(-1))
            out.append(gap.sum(-1).clamp_min(0.0).mean())
        return torch.stack(out)

    def fit(self, lr: float, *, batch: int, accum: int, verbose: bool) -> list[float]:
        """Train the prefix; returns each step's mean loss."""
        import torch

        cfg = self.cfg
        steps = cfg["steps"]
        warm = round(steps * min(0.5, cfg["warmup_ratio"]))

        def scale(step: int) -> float:
            if step < warm:
                return (step + 1) / warm
            return 0.55 + 0.45 * math.cos(math.pi * (step - warm) / max(1, steps - warm))

        kind = torch.optim.Muon if cfg["optim"] == "muon" else torch.optim.AdamW
        opt = kind([self.prefix], lr=lr, weight_decay=cfg["weight_decay"])
        plan = torch.optim.lr_scheduler.LambdaLR(opt, scale)
        picks = (i for _ in itertools.count() for i in self.rng.sample(self.train, len(self.train)))
        curve = []
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            seen = []
            for _ in range(accum):
                found = self.losses(list(itertools.islice(picks, batch)))
                (found.mean() / accum).backward()
                seen.append(found.detach())
            torch.nn.utils.clip_grad_norm_([self.prefix], 1.0)
            opt.step()
            plan.step()
            curve.append(float(torch.cat(seen).mean()))
            if verbose and ((step + 1) % 25 == 0 or step in (0, steps - 1)):
                print(f"[cartridge] step {step + 1}/{steps} loss={curve[-1]:.4f}", flush=True)
        return curve

    def held_out(self, rows: Sequence[int], *, use_prefix: bool, batch: int) -> list[float]:
        import torch

        with torch.no_grad():
            chunks = (rows[s : s + batch] for s in range(0, len(rows), batch))
            found = [self.losses(c, use_prefix=use_prefix, train=False) for c in chunks]
            return torch.cat(found).tolist() if found else []


def evaluate_cartridge_ship_gate(
    base: Sequence[float],
    tuned: Sequence[float],
    *,
    metric: str = "top_k_kl",
    groups: Sequence[str] | None = None,
    min_eval_items: int = 6,
    strict_gate: bool = False,
) -> dict[str, Any]:
    """Judge held-out losses without and with the prefix, one vote per group (sign test)."""
    short = "nll" if metric == "length_normalized_nll" else "kl"
    shown = "length-normalized NLL" if short == "nll" else "Top-K KL"
    votes: dict[Any, list[tuple[float, float]]] = {}
    for key, pair in zip(groups or range(len(base)), zip(base, tuned, strict=True), strict=True):
        votes.setdefault(key, []).append(pair)
    pairs = [[pol.mean(side) for side in zip(*v, strict=True)] for v in votes.values()]
    n = len(pairs)
    facts: dict[str, Any] = {"metric": metric, "n_items": n, "n_raw_items": len(base)}

    def verdict(outcome: str, why: str) -> dict[str, Any]:
        return pol.gate_verdict(outcome, why, strict=strict_gate, **facts)

    if not n:
        return verdict("indeterminate", "No held-out items evaluated; inconclusive.")
    before, after = (pol.mean(side) for side in zip(*pairs, strict=True))
    if not math.isfinite(before + after):
        return verdict("regressed", f"Non-finite held-out {shown}.")
    better, worse, ties = sign_counts(*zip(*pairs, strict=True), higher_is_better=False)
    p = mcnemar_exact(gains=worse, losses=better)[0]
    percent = (before - after) / before * 100 if before > 1e-12 else 0.0
    facts |= {
        f"base_{short}": round(before, 6),
        f"cartridge_{short}": round(after, 6),
        f"{short}_reduction": round(before - after, 6),
        f"{short}_reduction_pct": round(percent, 2),
        "improved_count": better,
        "regressed_count": worse,
        "ties_count": ties,
        "p_value": round(p, 6),
    }
    moved = f"base_{short}={before:.4f} -> cartridge_{short}={after:.4f}, p={p:.4g}"
    if n < min_eval_items:
        return verdict("indeterminate", f"Only {n} held-out item(s) (< {min_eval_items}).")
    if before - after <= 1e-12 or better <= worse:
        outcome = "regressed" if before - after < -1e-12 else "indeterminate"
        return verdict(outcome, f"Prefix cartridge did not reduce {shown} ({moved}).")
    if p >= ALPHA:
        return verdict("indeterminate", f"{shown} reduction not significant ({moved}).")
    return verdict("certified", f"Reduced held-out {shown} by {percent:.1f}% ({moved}).")


def _split(run: pol.Run, rows: list[Any], heldout: list[Any], given: bool) -> list[str]:
    """Deal the rows, or keep the caller's own held-out rows apart; returns each row's group."""
    if not (given and run.judged):
        return run.split(names_of(r, _prompt_id(r)) for r in rows)
    # The caller's split may have had to part a session.
    every = ({**r, "session_id": None} for r in (*rows, *heldout))
    groups = linked(names_of(r, _prompt_id(r)) for r in every)
    shared = set(groups[: len(rows)]) & set(groups[len(rows) :])
    if shared:
        raise ActuatorRefusal(
            f"Detected data leakage ({len(shared)} shared split keys or prompts) "
            "between cartridge train and held-out rows.",
            code="data_leakage",
            facts={"overlap_count": len(shared)},
        )
    at = list(range(len(groups)))
    run.folds = {"train": at[: len(rows)], "select": [], "report": at[len(rows) :]}
    return groups


def run_cartridge_recipe(
    recipe: Any,
    *,
    rows: Sequence[Mapping[str, Any]],
    heldout_rows: Sequence[Mapping[str, Any]] | None = None,
    run_dir: Path,
    output_dir: Path,
    eval_mode: str = "fast",
    verbose: bool = False,
) -> Any:
    """Train, evaluate, and package a ``cartridge_bundle``."""
    import torch

    run = pol.Run(recipe, output_dir, eval_mode)
    cfg = run.cfg
    expert = cfg["mode"] == "rl_expert"
    held = heldout_rows or []
    if expert:
        rows = _answered(rows, run, Path(run_dir) / "teacher_completions.jsonl")
        cache = Path(run_dir) / "teacher_completions_heldout.jsonl"
        held = _answered(held, run, cache) if held else []
    else:
        text = pol.clean_str(cfg["context_text"])
        if not text and cfg["context_file"]:
            path = Path(cfg["context_file"]).expanduser()
            if not path.is_file():
                raise ActuatorRefusal(f"Cartridge context_file does not exist: {path}")
            text = pol.clean_str(path.read_text(encoding="utf-8"))
        named = (pol.clean_str(r.get("context") or r.get("context_text")) for r in rows)
        text = text or next(filter(None, named), None)
        if not text:
            raise ActuatorRefusal(
                "Context cartridge requires context_text, context_file, or row 'context'."
            )
        cfg["document"] = text
        rows = normalize_cartridge_rows(rows)
        held = normalize_cartridge_rows(held) if held else []
    groups = _split(run, rows, held, heldout_rows is not None)

    with run.backbone() as (model, tok):
        run.base |= {
            "system_header_token_ids": _system_header_ids(tok),
            "bos_token_id": _bos_id(tok, model),
        }
        trainer = _PrefixTrainer(model, tok, run, [*rows, *held], groups)
        facts = {
            "mode": cfg["mode"],
            "cartridge_kind": CARTRIDGE_KIND,
            "insert_position": cfg["insert_position"],
            "optimizer": cfg["optim"] or "adamw",
            "num_prefix_tokens": cfg["num_prefix_tokens"],
        }
        if expert:
            told = ("prefix_robust_prob", "prefix_robust_max_tokens", "teacher_model")
        else:
            told = ("top_k", "temperature")
            total = len(trainer.document)
            longest = max(len(ex.ask) + len(ex.answer) for ex in trainer.examples)
            used = min(total, max(1, trainer.max_len - longest))
            dfacts = {
                "context_sha256": hashlib.sha256(cfg["document"].encode()).hexdigest(),
                "context_token_count": total,
                "context_tokens_used": used,
                "context_truncated": used < total,
            }
            if used < total:
                why = f"Cartridge context_text ({total} tok) truncated to {used} at max_seq_len={trainer.max_len}."
                if cfg["strict_context"]:
                    raise ActuatorRefusal(
                        why, code="refused", facts={**dfacts, "max_seq_len": trainer.max_len}
                    )
                log.warning("%s", why)
                dfacts["context_truncation_warning"] = why
            facts |= dfacts
        facts |= {k: cfg[k] for k in told if cfg[k] is not None}
        if expert and torch.cuda.is_available() and model.supports_gradient_checkpointing:
            model.gradient_checkpointing_enable({"use_reentrant": False})
            model.train()
            for module in model.modules():
                if isinstance(module, torch.nn.modules.dropout._DropoutNd):
                    module.eval()
        batch = cfg["per_device_train_batch_size"]
        accum = cfg["gradient_accumulation_steps"]
        curve = trainer.fit(cfg["learning_rate"], batch=batch, accum=accum, verbose=verbose)
        if expert:
            facts["robust_applied_examples"] = trainer.borrowed_rows
        model.eval()
        report = run.folds["report"]
        before, after = (
            trainer.held_out(report, use_prefix=on, batch=batch) for on in (False, True)
        )
        gate = evaluate_cartridge_ship_gate(
            before,
            after,
            metric=trainer.metric,
            groups=[groups[i] for i in report],
            min_eval_items=cfg["min_eval_items"],
            strict_gate=run.strict,
        )
        return run.finish(
            {"prefix_embeddings": trainer.prefix},
            facts=facts,
            config={
                "master_dtype": "float32",
                "forward_dtype": str(trainer.embed.weight.dtype).removeprefix("torch."),
                "hidden_size": trainer.prefix.shape[1],
                "max_seq_len": cfg["max_length"],
                "supported_outputs": list(CARTRIDGE_SUPPORTED_OUTPUTS),
                "unsupported_targets": list(CARTRIDGE_UNSUPPORTED_TARGETS),
            },
            report={k: v for k, v in gate.items() if "kl" in k or "nll" in k or k == "metric"},
            steps=len(curve),
            train_loss=pol.mean(curve),
            gate=gate,
            heldout=(trainer.metric, before, after),
        )

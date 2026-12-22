"""Local runtime handles for Actuator ``decision`` and ``router`` specialist bundles.

Strictly zero top-level PyTorch imports: bundle integrity verification (SHA-256 via
``bundle_manifest.json``), contract validation (``ContractMismatch`` / ``IntegrityError``),
multi-provider request normalization, and pure-NumPy head inference work with zero ``torch``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin

from actuator.adapters.specialist._common import (
    forward_mlp_numpy,
    load_safetensors_numpy,
    load_verified_bundle_files,
    normalize_role,
    positive_int,
    validate_mlp_tensors,
    validate_positive_finite,
)
from actuator.adapters.specialist.policy import (
    ContractMismatch,
    IntegrityError,
    RouterPolicy,
    decision_fingerprint,
    router_fingerprint,
)

log = logging.getLogger(__name__)
_NUMBER_RE = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")


@dataclass(frozen=True)
class YesNoAnswer:
    """Boolean (``noul``) decision answer."""

    value: bool
    probability: float


@dataclass(frozen=True)
class ChoiceAnswer:
    """Categorical (``choice``) decision answer."""

    value: str
    confidence: float
    probabilities: dict[str, float]


@dataclass(frozen=True)
class ScoreAnswer:
    """Ordinal (``score``) decision answer."""

    value: Any
    expected: float | None
    confidence: float
    probabilities: dict[str, float]


Answer = Union[YesNoAnswer, ChoiceAnswer, ScoreAnswer]


class Answers(Mapping[str, Answer]):
    """Per-question answers indexed by attribute or key (``r.answers.category``)."""

    def __init__(self, answers: Mapping[str, Answer]) -> None:
        self._answers = dict(answers)

    def __getattr__(self, name: str) -> Answer:
        try:
            return self._answers[name]
        except KeyError:
            raise AttributeError(
                f"no answer for {name!r} (asked: {', '.join(self._answers) or 'none'})"
            ) from None

    def __getitem__(self, name: str) -> Answer:
        return self._answers[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._answers)

    def __len__(self) -> int:
        return len(self._answers)

    def __repr__(self) -> str:
        return f"Answers({self._answers!r})"


@dataclass(frozen=True)
class DecisionResult:
    """Result returned by :meth:`DecisionHandle.decide`."""

    data: Any
    values: dict[str, Any]
    answers: Answers
    bundle_manifest_sha256: str = ""
    fallback: bool = False
    fallback_reason: str | None = None

    def __getattr__(self, name: str) -> Any:
        values = self.__dict__.get("values", {})
        if name in values:
            return values[name]
        raise AttributeError(name)

    @property
    def value(self) -> Any:
        if len(self.values) != 1:
            raise AttributeError(
                (
                    "value needs exactly one answer; this decision has "
                    f"{', '.join(self.values) or 'none'}."
                )
            )
        return next(iter(self.values.values()))


@dataclass(frozen=True)
class RouterSelection:
    """Result returned by :meth:`RouterHandle.select`."""

    model: str
    confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    policy: str = "utility"
    fallback: bool = False
    fallback_reason: str | None = None
    bundle_manifest_sha256: str = ""


# ---------------------------------------------------------------------------
# Pure-NumPy / math head forward passes (zero torch, exact float64 reference)
# ---------------------------------------------------------------------------


def _entropy_confidence(probs: Sequence[float]) -> float:
    k = len(probs)
    if k <= 1:
        return 1.0
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    return min(1.0, max(0.0, 1.0 - entropy / math.log(k)))


def _forward_residual_head(
    *,
    kind: str,
    options: Sequence[str],
    tensors: Mapping[str, Any],
    name: str,
    temperature: float,
    layer_norm_eps: float,
    h: Any,
    z: Sequence[float],
    threshold: float = 0.5,
    levels: Sequence[Any] | None = None,
) -> Answer:
    """Exact float64 ``ResidualHead`` inference matching training readout to < 1e-6."""
    import numpy as np

    z_arr = np.asarray(z, dtype=np.float64).reshape(-1)
    k_out = 1 if kind == "noul" else len(options)
    if kind == "noul":
        if z_arr.shape[0] < 2:
            raise ValueError(
                f"Question {name!r} (noul) requires 2 base logits, got {z_arr.shape[0]}."
            )
        base = np.array([z_arr[0] - z_arr[1]], dtype=np.float64)
    else:
        if z_arr.shape[0] < k_out:
            raise ValueError(
                f"Question {name!r} ({kind}) requires {k_out} base logits, got {z_arr.shape[0]}."
            )
        base = z_arr[:k_out]

    logits = forward_mlp_numpy(
        tensors,
        h,
        layer_norm_eps=layer_norm_eps,
        prefix=f"{name}.",
        base=base,
        label=f"Decision head {name!r}",
    )
    if kind == "noul":
        scaled = float(logits[0]) / float(temperature)
        prob = (
            1.0 / (1.0 + math.exp(-scaled))
            if scaled >= 0.0
            else math.exp(scaled) / (1.0 + math.exp(scaled))
        )
        return YesNoAnswer(value=bool(prob >= float(threshold)), probability=float(prob))

    scaled = logits / float(temperature)
    exp_v = np.exp(scaled - float(scaled.max()))
    probs_list = [float(v) for v in (exp_v / float(exp_v.sum()))]
    conf = _entropy_confidence(probs_list)

    if kind == "score":
        lv_vals = (
            list(levels) if levels is not None and len(levels) == len(options) else list(options)
        )
        best_idx = max(range(len(probs_list)), key=lambda i: (probs_list[i], -i))
        numeric: list[float] | None = None
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in lv_vals):
            numeric = [float(v) for v in lv_vals]
        elif all(isinstance(v, str) and _NUMBER_RE.fullmatch(v.strip()) for v in lv_vals):
            numeric = [float(v.strip()) for v in lv_vals]
        expected = (
            float(sum(val * pr for val, pr in zip(numeric, probs_list, strict=True)))
            if numeric is not None
            else float(sum(idx * pr for idx, pr in enumerate(probs_list)))
        )
        return ScoreAnswer(
            value=lv_vals[best_idx],
            expected=expected,
            confidence=conf,
            probabilities={str(lv): pr for lv, pr in zip(lv_vals, probs_list, strict=True)},
        )
    dist = {str(opt): pr for opt, pr in zip(options, probs_list, strict=True)}
    return ChoiceAnswer(
        value=str(max(options, key=lambda o: dist[str(o)])), confidence=conf, probabilities=dist
    )


def _forward_router_head(
    *, tensors: Mapping[str, Any], layer_norm_eps: float, h: Any
) -> list[float]:
    """Exact float64 ``RouterMLPHead`` inference returning raw logits per candidate."""
    logits = forward_mlp_numpy(tensors, h, layer_norm_eps=layer_norm_eps, label="Router head")
    return [float(v) for v in logits.reshape(-1)]


# ---------------------------------------------------------------------------
# Decision Schema Parsing & Contract Checking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LocalQuestionSpec:
    name: str
    kind: Literal["noul", "choice", "score"]
    options: tuple[str, ...]
    levels: tuple[Any, ...] | None = None


def _spec_from_values(name: str, vals: Sequence[Any]) -> _LocalQuestionSpec:
    if all(isinstance(v, bool) for v in vals):
        return _LocalQuestionSpec(name=name, kind="noul", options=("true", "false"))
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        return _LocalQuestionSpec(
            name=name, kind="score", options=tuple(str(v) for v in vals), levels=tuple(vals)
        )
    return _LocalQuestionSpec(name=name, kind="choice", options=tuple(str(v) for v in vals))


def _annotation_to_question(name: str, ann: Any) -> _LocalQuestionSpec:
    if ann is bool:
        return _LocalQuestionSpec(name=name, kind="noul", options=("true", "false"))
    if get_origin(ann) is Literal:
        args = get_args(ann)
        if not args or len(args) < 2:
            raise ContractMismatch(f"Field {name!r}: Literal must declare at least 2 values.")
        return _spec_from_values(name, args)
    if isinstance(ann, type) and not issubclass(ann, Sequence):
        members = getattr(ann, "__members__", None)
        if isinstance(members, Mapping) and members:
            return _spec_from_values(name, [m.value for m in members.values()])
    raise ContractMismatch(
        f"Field {name!r} has unsupported annotation {ann!r}; expected bool, Literal[...], or Enum."
    )


def _questions_from_json_schema(schema: Mapping[str, Any]) -> dict[str, _LocalQuestionSpec]:
    props = schema.get("properties")
    if not isinstance(props, Mapping) or not props:
        raise ContractMismatch("JSON Schema must define non-empty 'properties'.")
    out: dict[str, _LocalQuestionSpec] = {}
    for name, prop in props.items():
        if not isinstance(prop, Mapping):
            continue
        ptype = prop.get("type")
        enum_vals = prop.get("enum")
        if ptype == "boolean":
            out[str(name)] = _LocalQuestionSpec(
                name=str(name), kind="noul", options=("true", "false")
            )
        elif (
            isinstance(enum_vals, Sequence)
            and not isinstance(enum_vals, (str, bytes))
            and len(enum_vals) >= 2
        ):
            out[str(name)] = _spec_from_values(str(name), enum_vals)
        elif ptype == "integer" and "minimum" in prop and "maximum" in prop:
            lo = int(prop["minimum"])
            hi = int(prop["maximum"])
            if hi <= lo:
                raise ContractMismatch(f"JSON Schema field {name!r}: maximum must exceed minimum.")
            vals = tuple(range(lo, hi + 1))
            out[str(name)] = _LocalQuestionSpec(
                name=str(name), kind="score", options=tuple(str(v) for v in vals), levels=vals
            )
        else:
            raise ContractMismatch(
                f"JSON Schema field {name!r} cannot be mapped to a decision question."
            )
    return out


def _extract_local_schema_questions(schema: Any) -> dict[str, _LocalQuestionSpec]:
    """Extract question specs from a Pydantic model, dict schema, or question-spec mapping."""
    if schema is None:
        return {}
    if isinstance(schema, Mapping):
        if "properties" in schema and isinstance(schema["properties"], Mapping):
            return _questions_from_json_schema(schema)
        out: dict[str, _LocalQuestionSpec] = {}
        for q_name, spec in schema.items():
            if not isinstance(spec, Mapping):
                raise ContractMismatch(
                    f"Schema entry for {q_name!r} must be a mapping, got {type(spec).__name__}."
                )
            raw_type = str(spec.get("type") or "").strip().lower()
            if raw_type in ("bool", "boolean", "yes_no", "noul"):
                out[str(q_name)] = _LocalQuestionSpec(
                    name=str(q_name), kind="noul", options=("true", "false")
                )
            elif raw_type == "choice":
                opts = spec.get("options") or (
                    list(spec["criteria"].keys())
                    if isinstance(spec.get("criteria"), Mapping)
                    else None
                )
                if (
                    not isinstance(opts, Sequence)
                    or isinstance(opts, (str, bytes))
                    or len(opts) < 2
                ):
                    raise ContractMismatch(
                        f"Schema choice question {q_name!r} must declare at least 2 options."
                    )
                out[str(q_name)] = _LocalQuestionSpec(
                    name=str(q_name), kind="choice", options=tuple(str(o) for o in opts)
                )
            elif raw_type == "score":
                lvs = spec.get("levels") or spec.get("options") or spec.get("criteria")
                if not isinstance(lvs, Sequence) or isinstance(lvs, (str, bytes)) or len(lvs) < 2:
                    raise ContractMismatch(
                        f"Schema score question {q_name!r} must declare at least 2 levels."
                    )
                out[str(q_name)] = _LocalQuestionSpec(
                    name=str(q_name),
                    kind="score",
                    options=tuple(str(v) for v in lvs),
                    levels=tuple(lvs),
                )
            else:
                raise ContractMismatch(
                    f"Unsupported schema question type {raw_type!r} for {q_name!r}."
                )
        return out
    model_fields = getattr(schema, "model_fields", None)
    if isinstance(model_fields, Mapping) and model_fields:
        return {
            str(fn): _annotation_to_question(str(fn), getattr(fi, "annotation", None))
            for fn, fi in model_fields.items()
        }
    if dataclasses.is_dataclass(schema):
        return {f.name: _annotation_to_question(f.name, f.type) for f in dataclasses.fields(schema)}
    raise TypeError(
        (
            "schema must be a Pydantic BaseModel class, dataclass, JSON Schema dict, or "
            f"question-spec mapping; got {type(schema).__name__}."
        )
    )


def _level_key(val: Any) -> Any:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str) and _NUMBER_RE.fullmatch(val.strip()):
        return float(val.strip())
    return str(val)


def _check_decision_contract(
    local_questions: Mapping[str, _LocalQuestionSpec],
    trained_questions: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], list[str]]:
    errors = []
    warnings = []
    trained_names = list(trained_questions)
    for name, local in local_questions.items():
        trained = trained_questions.get(name)
        if trained is None:
            errors.append(
                (
                    f"{name}: not a question the bundle was trained on (trained: "
                    f"{', '.join(trained_names)})"
                )
            )
            continue
        t_type = str(trained.get("type") or "")
        t_opts = tuple(str(o) for o in (trained.get("options") or ()))
        if t_type != local.kind:
            errors.append(
                f"{name}: bundle trained as {t_type!r}, caller schema expects {local.kind!r}"
            )
            continue
        if local.kind == "choice":
            extra = [o for o in local.options if o not in t_opts]
            missing = [o for o in t_opts if o not in local.options]
            errors.extend(f"{name}: option {o!r} was not trained in this bundle" for o in extra)
            errors.extend(
                f"{name}: bundle can output {o!r}, which caller schema forbids" for o in missing
            )
            if not extra and not missing and local.options != t_opts:
                warnings.append(f"{name}: options appear in a different order than training")
        elif local.kind == "score":
            if len(local.options) != len(t_opts):
                errors.append(
                    (
                        f"{name}: trained with {len(t_opts)} levels, caller schema has "
                        f"{len(local.options)}"
                    )
                )
            else:
                t_lvs = trained.get("levels")
                if (
                    isinstance(t_lvs, Sequence)
                    and not isinstance(t_lvs, (str, bytes))
                    and local.levels is not None
                ):
                    if [_level_key(v) for v in t_lvs] != [_level_key(v) for v in local.levels]:
                        errors.append(
                            (
                                f"{name}: trained score levels {list(t_lvs)} differ from "
                                f"caller schema {list(local.levels)}"
                            )
                        )
    warnings.extend(
        f"{t}: trained in bundle, omitted by caller schema"
        for t in trained_names
        if t not in local_questions
    )
    return errors, warnings


# ---------------------------------------------------------------------------
# Multi-Provider Request Normalization for RouterHandle.select(...)
# ---------------------------------------------------------------------------


def _extract_text_parts(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        for key in ("text", "content"):
            if isinstance(content.get(key), str):
                return content[key]
        return json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, Mapping):
                for key in ("text", "content"):
                    if isinstance(part.get(key), str):
                        chunks.append(part[key])
                        break
        return "\n".join(c for c in chunks if c)
    return str(content)


def normalize_router_request(request: Any) -> list[dict[str, str]]:
    """Normalize OpenAI Chat, OpenAI Responses, Anthropic Messages, Gemini, or raw input."""
    if isinstance(request, str):
        text = request.strip()
        if not text:
            raise ValueError("Router request text must be non-empty.")
        return [{"role": "user", "content": text}]
    if isinstance(request, Sequence) and not isinstance(request, (bytes, bytearray)):
        msgs: list[dict[str, str]] = []
        for item in request:
            if not isinstance(item, Mapping) or "role" not in item:
                raise ValueError("Message list entries must be mappings with a 'role' key.")
            msgs.append(
                {
                    "role": normalize_role(item["role"]),
                    "content": _extract_text_parts(item.get("content")),
                }
            )
        if not msgs:
            raise ValueError("Router request messages list must be non-empty.")
        return msgs
    if not isinstance(request, Mapping):
        raise TypeError(
            (
                "Router request must be a mapping, message list, or string; got "
                f"{type(request).__name__}."
            )
        )

    messages: list[dict[str, str]] = []
    if "contents" in request:
        sys_inst = request.get("systemInstruction") or request.get("system_instruction")
        if sys_inst is not None:
            sys_txt = _extract_text_parts(
                sys_inst.get("parts")
                if isinstance(sys_inst, Mapping) and "parts" in sys_inst
                else sys_inst
            )
            if sys_txt:
                messages.append({"role": "system", "content": sys_txt})
        raw = request.get("contents")
        if isinstance(raw, str):
            messages.append({"role": "user", "content": raw})
        elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
            for turn in raw:
                if isinstance(turn, str):
                    messages.append({"role": "user", "content": turn})
                elif isinstance(turn, Mapping):
                    parts = turn.get("parts") if "parts" in turn else turn.get("content")
                    messages.append(
                        {
                            "role": normalize_role(turn.get("role")),
                            "content": _extract_text_parts(parts),
                        }
                    )
        if not messages:
            raise ValueError("Gemini router request has empty 'contents'.")
        return messages

    if "input" in request and "messages" not in request:
        if isinstance(request.get("instructions"), str) and request["instructions"].strip():
            messages.append({"role": "system", "content": request["instructions"].strip()})
        raw = request.get("input")
        if isinstance(raw, str) and raw.strip():
            messages.append({"role": "user", "content": raw})
        elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
            for item in raw:
                if isinstance(item, str):
                    messages.append({"role": "user", "content": item})
                elif isinstance(item, Mapping):
                    messages.append(
                        {
                            "role": normalize_role(item.get("role")),
                            "content": _extract_text_parts(item.get("content")),
                        }
                    )
        if not messages:
            raise ValueError("OpenAI Responses router request has empty 'input'.")
        return messages

    if "messages" in request:
        if request.get("system") is not None:
            sys_txt = _extract_text_parts(request["system"])
            if sys_txt:
                messages.append({"role": "system", "content": sys_txt})
        raw_msgs = request.get("messages")
        if not isinstance(raw_msgs, Sequence) or isinstance(raw_msgs, (str, bytes)) or not raw_msgs:
            raise ValueError("Router request 'messages' must be a non-empty list.")
        for turn in raw_msgs:
            if not isinstance(turn, Mapping) or "role" not in turn:
                raise ValueError("Each message turn must be a mapping with 'role'.")
            messages.append(
                {
                    "role": normalize_role(turn["role"]),
                    "content": _extract_text_parts(turn.get("content")),
                }
            )
        return messages

    raise ValueError(
        "Unrecognized router request payload; expected OpenAI Chat ('messages'), "
        "OpenAI Responses ('input'), Anthropic ('messages' + optional 'system'), or Gemini ('contents')."
    )


# ---------------------------------------------------------------------------
# DecisionHandle & RouterHandle
# ---------------------------------------------------------------------------


def _normalize_state_input(x: Any) -> Any:
    if isinstance(x, (str, list)):
        return x
    if isinstance(x, Mapping):
        return dict(x)
    dump = getattr(x, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return dataclasses.asdict(x)
    if isinstance(x, Sequence) and not isinstance(x, (bytes, bytearray)):
        return list(x)
    raise TypeError(
        (
            "decide() takes text, a JSON object (dict, dataclass, or Pydantic model), or "
            f"chat messages list; got {type(x).__name__}."
        )
    )


def _construct_schema_value(schema: Any, values: Mapping[str, Any]) -> Any:
    if schema is None or isinstance(schema, Mapping):
        return dict(values)
    construct = getattr(schema, "model_construct", None)
    if callable(construct):
        return construct(**values)
    if dataclasses.is_dataclass(schema) and isinstance(schema, type):
        try:
            return schema(**values)
        except TypeError:
            return dict(values)
    return dict(values)


def _dump_default(instance: Any) -> dict[str, Any]:
    if isinstance(instance, Mapping):
        return dict(instance)
    dump = getattr(instance, "model_dump", None)
    if callable(dump):
        out = dump()
        if isinstance(out, dict):
            return out
    if dataclasses.is_dataclass(instance) and not isinstance(instance, type):
        return dataclasses.asdict(instance)
    return dict(getattr(instance, "__dict__", {}))


def _validate_decision_bundle_questions(
    questions: Mapping[str, Any], heads: Mapping[str, Any]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    val_q: dict[str, dict[str, Any]] = {}
    val_h: dict[str, dict[str, Any]] = {}
    for q_raw, q_spec in questions.items():
        q_name = str(q_raw)
        if not isinstance(q_spec, Mapping):
            raise IntegrityError(f"Decision question {q_name!r} metadata must be a mapping.")
        q_type = q_spec.get("type")
        opts = q_spec.get("options")
        if q_type not in ("noul", "choice", "score"):
            raise ContractMismatch(
                f"Decision question {q_name!r} has unsupported type {q_type!r}.",
                errors=(f"{q_name}: invalid question type {q_type!r}",),
            )
        if (
            not isinstance(opts, Sequence)
            or isinstance(opts, (str, bytes))
            or len(opts) < 2
            or any(not isinstance(o, str) or not o for o in opts)
            or len(set(opts)) != len(opts)
        ):
            raise ContractMismatch(
                f"Decision question {q_name!r} has invalid 'options' metadata: {opts!r}.",
                errors=(f"{q_name}: invalid options metadata",),
            )
        if q_type == "noul" and len(opts) != 2:
            raise ContractMismatch(
                f"Decision noul question {q_name!r} must have exactly 2 options, got {len(opts)}.",
                errors=(f"{q_name}: noul question must have 2 options",),
            )
        if q_type == "score" and q_spec.get("levels") is not None:
            lvs = q_spec["levels"]
            if (
                not isinstance(lvs, Sequence)
                or isinstance(lvs, (str, bytes))
                or len(lvs) != len(opts)
            ):
                raise ContractMismatch(
                    f"Decision score question {q_name!r} 'levels' must match 'options' length.",
                    errors=(f"{q_name}: invalid levels metadata",),
                )
        h_meta = heads.get(q_name)
        if not isinstance(h_meta, Mapping):
            raise IntegrityError(f"Decision bundle config missing head entry for {q_name!r}.")
        validate_positive_finite(
            h_meta.get("temperature"), f"heads[{q_name!r}].temperature", err_cls=IntegrityError
        )
        val_q[q_name], val_h[q_name] = dict(q_spec), dict(h_meta)
    return val_q, val_h


class DecisionHandle:
    """Verified local runtime handle for an Actuator ``decision`` specialist bundle."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        schema: Any = None,
        thresholds: Mapping[str, float] | None = None,
        device: str = "auto",
        feature_extractor: Callable[[Any, str, Mapping[str, Any]], tuple[Any, Sequence[float]]]
        | None = None,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        config, weights_bytes, manifest_sha, manifest = load_verified_bundle_files(
            self.bundle_dir,
            expected_kind="decision",
            config_filename="decision_config.json",
            weights_filename="decision_head.safetensors",
        )
        assert manifest is not None
        self.manifest = manifest
        self.manifest_sha256 = manifest_sha
        cfg_name = str(manifest["config_file"])
        head_name = str(manifest["head_file"])
        if config.get("format") != "decision_bundle":
            raise ContractMismatch(
                f"{cfg_name!r} is not a valid decision_bundle config.",
                errors=("invalid decision_config.json format",),
            )
        if not isinstance(config.get("base_model"), str) or not config["base_model"].strip():
            raise ContractMismatch(
                f"Decision bundle config {cfg_name!r} is missing required 'base_model'.",
                errors=("missing base_model in decision_config.json",),
            )
        questions = config.get("questions")
        heads = config.get("heads")
        head_meta = config.get("head")
        if (
            not isinstance(questions, Mapping)
            or not questions
            or not isinstance(heads, Mapping)
            or not isinstance(head_meta, Mapping)
        ):
            raise IntegrityError(f"{cfg_name!r} is missing required questions/heads metadata.")
        expected_fp = config.get("fingerprint")
        if not isinstance(expected_fp, str) or not expected_fp.strip():
            raise ContractMismatch(
                f"Decision bundle config {cfg_name!r} is missing required 'fingerprint'.",
                errors=("missing fingerprint in decision_config.json",),
            )
        actual_fp = decision_fingerprint(questions)
        if actual_fp != expected_fp:
            raise ContractMismatch(
                f"Decision bundle fingerprint mismatch in {cfg_name!r}.",
                errors=(f"expected fingerprint {expected_fp}, got {actual_fp}",),
            )

        self.layer_norm_eps = validate_positive_finite(
            head_meta.get("layer_norm_eps", 1e-5), "head.layer_norm_eps", err_cls=IntegrityError
        )
        self.config = config
        self.questions, self.heads = _validate_decision_bundle_questions(questions, heads)
        self.schema = schema
        self.device = device
        self._feature_extractor = feature_extractor
        self._lazy_backbone: Any = None
        self._lazy_tokenizer: Any = None
        self._local_questions: dict[str, _LocalQuestionSpec] = {}
        if schema is not None:
            self._local_questions = _extract_local_schema_questions(schema)
            errors, _ = _check_decision_contract(self._local_questions, self.questions)
            if errors:
                raise ContractMismatch(
                    "Decision schema does not match trained bundle contract: " + "; ".join(errors),
                    errors=errors,
                )

        self._thresholds: dict[str, float] = {}
        for fn, th in (thresholds or {}).items():
            q_spec = self.questions.get(str(fn))
            if q_spec is None or q_spec.get("type") != "noul":
                raise ValueError(
                    f"thresholds[{fn!r}]: must name a boolean ('noul') question in the bundle."
                )
            if (
                isinstance(th, bool)
                or not isinstance(th, (int, float))
                or not (0.0 <= float(th) <= 1.0)
            ):
                raise ValueError(
                    f"thresholds[{fn!r}]: expected a probability in [0, 1], got {th!r}."
                )
            self._thresholds[str(fn)] = float(th)

        self._tensors = load_safetensors_numpy(weights_bytes, name=head_name)
        expected_hidden = positive_int(config.get("hidden_size"))
        for q_name, q_spec in self.questions.items():
            k_out = 1 if q_spec["type"] == "noul" else len(q_spec["options"])
            validate_mlp_tensors(
                self._tensors,
                expected_out=k_out,
                expected_hidden=expected_hidden,
                prefix=f"{q_name}.",
                has_alpha=True,
                label=f"Decision head for question {q_name!r}",
            )

    def check(self, schema: Any = None) -> dict[str, Any]:
        """Check ``schema`` (or this handle's configured schema) against the bundle contract."""
        target = schema if schema is not None else self.schema
        if target is None:
            return {"ok": True, "errors": [], "warnings": [], "questions": list(self.questions)}
        errors, warnings = _check_decision_contract(
            _extract_local_schema_questions(target), self.questions
        )
        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "questions": list(self.questions),
        }

    def _resolve_asked(self, only: Sequence[str] | None) -> list[str]:
        valid = list(self._local_questions) if self._local_questions else list(self.questions)
        if only is None:
            return valid
        names = [only] if isinstance(only, str) else [str(n) for n in only]
        if not names or len(set(names)) != len(names):
            raise ValueError(
                f"only= must name distinct non-empty questions from {valid}; got {names}."
            )
        unknown = [n for n in names if n not in valid]
        if unknown:
            raise ContractMismatch(
                f"Unknown question(s) {unknown} requested in only=; available: {valid}.",
                errors=[f"unknown question {n!r}" for n in unknown],
            )
        return names

    def _extract_features(
        self, state: Any, q_name: str, q_spec: Mapping[str, Any]
    ) -> tuple[Any, Sequence[float]]:
        if self._feature_extractor is not None:
            return self._feature_extractor(state, q_name, q_spec)
        from actuator.adapters.specialist.decision import (
            extract_single_decision_features,
            load_decision_backbone,
        )

        if self._lazy_backbone is None or self._lazy_tokenizer is None:
            self._lazy_backbone, self._lazy_tokenizer = load_decision_backbone(
                str(self.config["base_model"]),
                device=self.device,
                expected_tokenizer_fingerprint=self.config.get("tokenizer_fingerprint"),
                expected_hidden_size=self.config.get("hidden_size"),
            )
        return extract_single_decision_features(
            self._lazy_backbone,
            self._lazy_tokenizer,
            state=state,
            q_name=q_name,
            q_spec=q_spec,
            max_seq_len=int(self.config.get("max_seq_len", 4096)),
            read_twice_max_tokens=int(self.config.get("read_twice_max_tokens", 3000)),
        )

    def decide(
        self, x: Any, *, only: Sequence[str] | None = None, default: Any = None
    ) -> DecisionResult:
        """Answer trained questions about ``x``."""
        state = _normalize_state_input(x)
        asked = self._resolve_asked(only)
        try:
            parsed: dict[str, Answer] = {}
            for q_name in asked:
                q_spec = self.questions[q_name]
                h_meta = self.heads[q_name]
                h_vec, z_vec = self._extract_features(state, q_name, q_spec)
                local_q = self._local_questions.get(q_name)
                levels = (
                    local_q.levels
                    if (local_q is not None and local_q.levels is not None)
                    else q_spec.get("levels")
                )
                parsed[q_name] = _forward_residual_head(
                    kind=str(q_spec["type"]),
                    options=list(q_spec["options"]),
                    tensors=self._tensors,
                    name=q_name,
                    temperature=float(h_meta["temperature"]),
                    layer_norm_eps=self.layer_norm_eps,
                    h=h_vec,
                    z=z_vec,
                    threshold=self._thresholds.get(q_name, 0.5),
                    levels=levels,
                )
            values = {k: ans.value for k, ans in parsed.items()}
            return DecisionResult(
                data=_construct_schema_value(self.schema, values),
                values=values,
                answers=Answers(parsed),
                bundle_manifest_sha256=self.manifest_sha256,
            )
        except (IntegrityError, ContractMismatch, ValueError, TypeError):
            raise
        except Exception as exc:
            if default is None:
                raise
            log.warning(
                "decision bundle %s failed (%s); returning explicit default", self.bundle_dir, exc
            )
            dumped = _dump_default(default)
            return DecisionResult(
                data=default,
                values={n: dumped.get(n) for n in asked},
                answers=Answers({}),
                bundle_manifest_sha256=self.manifest_sha256,
                fallback=True,
                fallback_reason=str(exc),
            )

    def decide_many(
        self, xs: Iterable[Any], *, only: Sequence[str] | None = None, default: Any = None
    ) -> list[DecisionResult]:
        return [self.decide(x, only=only, default=default) for x in xs]


class RouterHandle:
    """Verified local runtime handle for an Actuator ``router`` specialist bundle."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        candidates: Sequence[str] | None = None,
        fallback: str | None = None,
        device: str = "auto",
        feature_extractor: Callable[[list[dict[str, str]]], Any] | None = None,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        config, weights_bytes, manifest_sha, manifest = load_verified_bundle_files(
            self.bundle_dir,
            expected_kind="router",
            config_filename="router_config.json",
            weights_filename="router_head.safetensors",
        )
        assert manifest is not None
        self.manifest = manifest
        self.manifest_sha256 = manifest_sha
        cfg_name = str(manifest["config_file"])
        head_name = str(manifest["head_file"])
        if config.get("format") != "router_bundle":
            raise ContractMismatch(
                f"{cfg_name!r} is not a valid router_bundle config.",
                errors=("invalid router_config.json format",),
            )
        if not isinstance(config.get("base_model"), str) or not config["base_model"].strip():
            raise ContractMismatch(
                f"Router bundle config {cfg_name!r} is missing required 'base_model'.",
                errors=("missing base_model in router_config.json",),
            )
        try:
            self.policy = RouterPolicy.from_config(config)
        except ValueError as exc:
            raise ContractMismatch(
                f"Invalid router_bundle config in {cfg_name!r}: {exc}", errors=(str(exc),)
            ) from None

        self.config = config
        self.candidates = self.policy.candidates
        self.fallback_model = self.policy.fallback_model
        self.device = device
        self._feature_extractor = feature_extractor
        self._lazy_backbone: Any = None
        self._lazy_tokenizer: Any = None

        expected_fp = config.get("fingerprint")
        if not isinstance(expected_fp, str) or not expected_fp.strip():
            raise ContractMismatch(
                f"Router bundle config {cfg_name!r} is missing required 'fingerprint'.",
                errors=("missing fingerprint in router_config.json",),
            )
        actual_fp = router_fingerprint(self.candidates, self.fallback_model)
        if actual_fp != expected_fp:
            raise ContractMismatch(
                f"Router bundle contract fingerprint mismatch in {cfg_name!r}.",
                errors=(f"expected fingerprint {expected_fp}, got {actual_fp}",),
            )
        if config.get("pooling") != "last_token" or config.get("truncation_side") != "left":
            raise ContractMismatch(
                (
                    "Router bundle has unsupported pooling/truncation_side contract: pooling="
                    f"{config.get('pooling')!r}, truncation_side="
                    f"{config.get('truncation_side')!r}."
                ),
                errors=("unsupported pooling or truncation_side",),
            )
        layer = config.get("layer")
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 1:
            raise ContractMismatch(
                f"Router bundle config has invalid layer={layer!r}.",
                errors=(f"invalid layer {layer!r}",),
            )

        contract_errors: list[str] = []
        if candidates is not None and set(str(c) for c in candidates) != set(self.candidates):
            contract_errors.append(
                (
                    f"candidates mismatch: caller={sorted(str(c) for c in candidates)}, "
                    f"bundle={sorted(self.candidates)}"
                )
            )
        if fallback is not None and str(fallback) != self.fallback_model:
            contract_errors.append(
                f"fallback mismatch: caller={fallback!r}, bundle={self.fallback_model!r}"
            )
        if contract_errors:
            raise ContractMismatch(
                "Router caller contract does not match trained bundle: "
                + "; ".join(contract_errors),
                errors=contract_errors,
            )

        head_meta = config.get("head")
        if not isinstance(head_meta, Mapping):
            raise IntegrityError(f"Router bundle config {cfg_name!r} is missing 'head' metadata.")
        self.layer_norm_eps = validate_positive_finite(
            head_meta.get("layer_norm_eps", 1e-5), "head.layer_norm_eps", err_cls=IntegrityError
        )
        self._tensors = load_safetensors_numpy(weights_bytes, name=head_name)
        validate_mlp_tensors(
            self._tensors,
            expected_out=len(self.candidates),
            expected_hidden=positive_int(config.get("hidden_size")),
            label=f"Router head ({head_name!r})",
            mismatch_out_as_contract=True,
        )

    def _extract_hidden(self, messages: list[dict[str, str]]) -> Any:
        if self._feature_extractor is not None:
            return self._feature_extractor(messages)
        from actuator.adapters.specialist.router import (
            extract_single_router_hidden,
            load_router_backbone,
        )

        if self._lazy_backbone is None or self._lazy_tokenizer is None:
            self._lazy_backbone, self._lazy_tokenizer = load_router_backbone(
                str(self.config["base_model"]),
                layer=int(self.config["layer"]),
                device=self.device,
                expected_chat_template_sha256=self.config.get("chat_template_sha256"),
                expected_tokenizer_fingerprint=self.config.get("tokenizer_fingerprint"),
                expected_hidden_size=self.config.get("hidden_size"),
                chat_template_kwargs=self.config.get("chat_template_kwargs"),
            )
        return extract_single_router_hidden(
            self._lazy_backbone,
            self._lazy_tokenizer,
            messages=messages,
            max_seq_len=int(self.config.get("max_seq_len", 4096)),
            chat_template_kwargs=self.config.get("chat_template_kwargs"),
        )

    def select(
        self,
        request: Any,
        *,
        strict: bool = False,
        allowed: Sequence[str] | None = None,
        fallback: str | None = None,
    ) -> RouterSelection:
        """Select a candidate model for an OpenAI, Anthropic, or Gemini request."""
        allowed_list: list[str] | None = None
        if allowed is not None:
            allowed_list = [str(m) for m in allowed]
            if not allowed_list or len(set(allowed_list)) != len(allowed_list):
                raise ContractMismatch(
                    f"allowed= must name distinct non-empty candidates; got {allowed_list}.",
                    errors=("invalid allowed list",),
                )
            unknown = [m for m in allowed_list if m not in self.candidates]
            if unknown:
                raise ContractMismatch(
                    (
                        f"Unknown candidate(s) {unknown} in allowed=; bundle trained on "
                        f"{list(self.candidates)}."
                    ),
                    errors=[f"unknown candidate {m!r}" for m in unknown],
                )
        eff_fallback = str(fallback) if fallback is not None else self.fallback_model
        if allowed_list is not None and eff_fallback not in allowed_list:
            eff_fallback = allowed_list[0]
        try:
            messages = normalize_router_request(request)
            logits = _forward_router_head(
                tensors=self._tensors,
                layer_norm_eps=self.layer_norm_eps,
                h=self._extract_hidden(messages),
            )
            out = self.policy.decide(logits, allowed=allowed_list)
            return RouterSelection(
                model=str(out["choice"]),
                confidence=float(out["confidence"]),
                probabilities=dict(out["probabilities"]),
                policy=self.policy.policy,
                bundle_manifest_sha256=self.manifest_sha256,
            )
        except (IntegrityError, ContractMismatch):
            raise
        except Exception as exc:
            if strict:
                raise
            log.warning(
                "router bundle %s failed (%s); failing open to %s",
                self.bundle_dir,
                exc,
                eff_fallback,
            )
            return RouterSelection(
                model=eff_fallback,
                policy=self.policy.policy,
                fallback=True,
                fallback_reason=str(exc),
                bundle_manifest_sha256=self.manifest_sha256,
            )


def open_decision(
    bundle_dir: str | Path,
    *,
    schema: Any = None,
    thresholds: Mapping[str, float] | None = None,
    device: str = "auto",
    feature_extractor: Callable[[Any, str, Mapping[str, Any]], tuple[Any, Sequence[float]]]
    | None = None,
) -> DecisionHandle:
    """Open and verify a trained Actuator ``decision`` specialist bundle."""
    return DecisionHandle(
        bundle_dir,
        schema=schema,
        thresholds=thresholds,
        device=device,
        feature_extractor=feature_extractor,
    )


def open_router(
    bundle_dir: str | Path,
    *,
    candidates: Sequence[str] | None = None,
    fallback: str | None = None,
    device: str = "auto",
    feature_extractor: Callable[[list[dict[str, str]]], Any] | None = None,
) -> RouterHandle:
    """Open and verify a trained Actuator ``router`` specialist bundle."""
    return RouterHandle(
        bundle_dir,
        candidates=candidates,
        fallback=fallback,
        device=device,
        feature_extractor=feature_extractor,
    )


__all__ = [
    "Answer",
    "Answers",
    "ChoiceAnswer",
    "ContractMismatch",
    "DecisionHandle",
    "DecisionResult",
    "IntegrityError",
    "RouterHandle",
    "RouterSelection",
    "ScoreAnswer",
    "YesNoAnswer",
    "_forward_residual_head",
    "_forward_router_head",
    "normalize_router_request",
    "open_decision",
    "open_router",
]

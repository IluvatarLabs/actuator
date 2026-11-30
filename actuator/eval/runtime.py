"""Task and resource qualification for an independently loaded artifact.

Stdlib contracts reuse export identity and deterministic probe scoring. This is
separate from a training receipt: callers supply their acceptance bounds, and
missing required measurements never become a pass. No inference engine lives here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from actuator.actuators.export import inspect_artifact
from actuator.audit.provenance import config_digest
from actuator.eval.stats import (
    ALPHA,
    minimal_detectable_regression,
    paired_verdict_statistics,
    pass_is_resolvable,
)
from actuator.probes import load_pack

#: The significance level, reused for the verdict-layer statistics.
_ALPHA = ALPHA

METRICS = frozenset({
    "p50_request_seconds", "p95_request_seconds", "requests_per_second",
    "output_tokens_per_second", "peak_process_rss_bytes", "peak_device_memory_bytes",
})

DEFAULT_BATCH_SIZE = 8
"""Prompts generated (or rows scored) together when ``evaluation.batch_size`` is undeclared:
transformers' own evaluation default (``TrainingArguments.per_device_eval_batch_size = 8``,
``training_args.py:1096``). A model the gate's measurement places partly in this computer's
memory is measured one at a time instead, lm-eval's Transformers default
(``adapters.trl.measure``). Lower it when a measurement runs out of memory."""


@dataclass(frozen=True)
class RuntimeProfile:
    """How a model is measured. A full profile names ``engine_version``, ``device``,
    ``dtype`` and ``max_new_tokens``. ``evaluation: {batch_size: N}`` alone is a profile too
    (:attr:`batch_only`): the run measures exactly as it does with no profile (its own
    numerics and generation, ``appliance.run_profile``) at that batch size, so the one knob
    a measurement that runs out of memory needs is reachable without the rest.
    :attr:`samples` and :attr:`vllm` are admitted beside it the same way: each changes how
    one measurement is taken, not the run's numerics."""

    engine_version: str | None = None
    device: str | None = None
    dtype: str | None = None
    max_new_tokens: int | None = None
    apply_chat_template: bool = True
    seed: int = 0
    warmup_requests: int = 0
    # Per-pack constraints: extraction grammar must not constrain retained math tasks.
    grammar_schemas: dict[str, dict[str, Any]] = field(default_factory=dict)
    batch_size: int | None = None
    """``evaluation.batch_size``: prompts per greedy batch, left-padded (``None``:
    :data:`DEFAULT_BATCH_SIZE`, or one at a time for a model placed partly in this computer's
    memory). Batched completions can differ from one-at-a-time ones in the last bits, so the
    reference cache is keyed on it and both ends of the gate use the untouched model's."""
    samples: int = 1
    """``evaluation.samples``: answers per prompt on the held-out ``reward`` check (GRPO's
    rows). 1, the default, is one greedy answer. Above 1, each prompt is answered
    that many times with GRPO's own sampling (TRL 1.14.2 ``GRPOConfig``: temperature 1.0,
    top_p 1.0, no top-k), each row's value is its mean reward (prime-rl's ``avg@k``), and
    pass@k is reported where every reward is 0 or 1 (prime-rl's rule,
    ``orchestrator/metrics.py`` ``pass_at_k``). Read by that check only."""
    vllm: bool = False
    """``evaluation.vllm``: run the ``lm-eval:<task>`` checks through lm-eval's vLLM backend
    (``lm_eval/models/vllm_causallms.py``, 0.4.13) rather than its transformers one, on Linux
    with an NVIDIA GPU and vLLM installed. Off by default. Both models of the gate are
    measured the same way (the reference cache is keyed on the whole profile)."""

    def __post_init__(self) -> None:
        if type(self.samples) is not int or self.samples <= 0:
            raise ValueError("samples must be a positive integer")
        if type(self.vllm) is not bool:
            raise ValueError("vllm must be true or false")
        if self.batch_only:
            more = (self.device, self.dtype, self.max_new_tokens) != (None, None, None) or (
                (self.apply_chat_template, self.seed, self.warmup_requests) != (True, 0, 0)
                or bool(self.grammar_schemas)
            )
            if (self.batch_size is None and self.samples == 1 and not self.vllm) or more:
                raise ValueError(
                    "evaluation: give batch_size, samples or vllm alone (the run's own "
                    "measurement, changed only there), or a whole profile with engine_version, "
                    "device, dtype and max_new_tokens"
                )
            if self.batch_size is not None and (
                type(self.batch_size) is not int or self.batch_size <= 0
            ):
                raise ValueError("batch_size must be a positive integer")
            return
        if not isinstance(self.engine_version, str) or not self.engine_version.strip():
            raise ValueError("runtime engine_version must be explicit")
        if not isinstance(self.device, str) or self.device not in {"cpu", "mps", "cuda"}:
            raise ValueError("runtime device must be cpu, mps, or cuda")
        if not isinstance(self.dtype, str) or self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("unsupported runtime dtype")
        if type(self.max_new_tokens) is not int or self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if type(self.warmup_requests) is not int or self.warmup_requests < 0:
            raise ValueError("warmup_requests must be a nonnegative integer")
        if type(self.seed) is not int or type(self.apply_chat_template) is not bool:
            raise ValueError("seed and apply_chat_template must be an integer and boolean")
        if (not isinstance(self.grammar_schemas, dict) or
                any(not isinstance(k, str) or not k.strip() or not isinstance(v, dict)
                    for k, v in self.grammar_schemas.items())):
            raise ValueError("grammar_schemas must map pack names to JSON schema objects")
        if self.batch_size is not None and (type(self.batch_size) is not int or self.batch_size <= 0):
            raise ValueError("batch_size must be a positive integer")

    @property
    def batch(self) -> int:
        """The batch size in force: the declared one, else :data:`DEFAULT_BATCH_SIZE`."""
        return self.batch_size or DEFAULT_BATCH_SIZE

    @property
    def batch_only(self) -> bool:
        """Whether only ``batch_size``, ``samples`` or ``vllm`` was declared
        (``engine_version`` absent): the run's own measurement changed only there, never a
        profile of its own numerics."""
        return self.engine_version is None


@dataclass(frozen=True)
class RuntimeAcceptance:
    minimum_scores: dict[str, float] = field(default_factory=dict)
    maximum_regressions: dict[str, float] = field(default_factory=dict)
    maximum_metrics: dict[str, float] = field(default_factory=dict)
    minimum_metrics: dict[str, float] = field(default_factory=dict)
    require_full_kl: bool = False

    def __post_init__(self) -> None:
        tables = (self.minimum_scores, self.maximum_regressions, self.maximum_metrics, self.minimum_metrics)
        if any(not isinstance(table, dict) or
               any(not isinstance(k, str) or not k.strip() for k in table) for table in tables):
            raise ValueError("acceptance tables must map nonempty names to numeric bounds")
        if type(self.require_full_kl) is not bool:
            raise ValueError("require_full_kl must be a boolean")
        if not self.minimum_scores:
            raise ValueError("at least one explicit task score bound is required")
        for table in (self.minimum_scores, self.maximum_regressions):
            if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                   for v in table.values()):
                raise ValueError("score bounds and regression tolerances must be fractions in [0, 1]")
        for table in (self.maximum_metrics, self.minimum_metrics):
            if set(table) - METRICS or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                                           for v in table.values()):
                raise ValueError("resource bounds need known metrics and finite nonnegative values")


def _scores(report: Mapping[str, Any]) -> dict[str, Any]:
    packs = {name: load_pack(name) for name in report["packs"]}
    expected = [(name, p.id) for name, pack in packs.items() for p in pack.prompts]
    if [(r["pack"], r["id"]) for r in report["rows"]] != expected:
        raise ValueError("runtime rows differ from the complete frozen request sequence")
    scores = {}
    for name, pack in packs.items():
        if report["packs"][name] != pack.as_dict():
            raise ValueError(f"{name}: workload identity differs from the frozen pack")
        rows = [r for r in report["rows"] if r["pack"] == name]
        if [r["id"] for r in rows] != [p.id for p in pack.prompts]:
            raise ValueError(f"{name}: missing, duplicate, or reordered completions")
        scores[name] = pack.score([r["completion"] for r in rows]).as_dict()
    return scores


def _paired_stats(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Exact paired statistics from two score dicts' per-item vectors.

    The per-item vectors already in every score are the data shape honest
    paired statistics need — nothing is re-measured. A rubric whose per-item
    scores are not binary outcomes gets no statistics rather than invented ones.
    """
    reference, candidate = before.get("per_probe"), after.get("per_probe")
    if not reference or not candidate:
        return {}
    return paired_verdict_statistics(reference, candidate, alpha=_ALPHA) or {}


def qualify_runtime(
    reference: Mapping[str, Any], candidate: Mapping[str, Any], acceptance: RuntimeAcceptance,
) -> dict[str, Any]:
    """Compare the candidate with the original reference, never a moving baseline.

    Re-score raw completions and recheck artifact bytes. A required full-KL check
    is unmeasured here: this evaluator scores tasks from completions and does not
    fabricate a KL.
    """
    from dataclasses import asdict

    checks: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "status": "failed", "checks": checks, "scores": {},
        "acceptance": asdict(acceptance), "acceptance_digest": config_digest(asdict(acceptance)),
        "reference_artifact": reference.get("artifact"),
        "candidate_artifact": candidate.get("artifact"),
    }
    try:
        for report in (reference, candidate):
            if report["status"] != "completed" or report["failures"]:
                raise ValueError("runtime execution did not complete")
            for key in ("artifact", "tokenizer"):
                identity = report[key]
                actual = inspect_artifact(identity["path"], format_name=identity["format"])
                if actual.digest != identity["digest"] or list(actual.files) != identity["files"]:
                    raise ValueError(f"{key}: artifact bytes changed")
        if any(reference["tokenizer"][key] != candidate["tokenizer"][key]
               for key in ("format", "digest", "files")):
            raise ValueError("reference and candidate tokenizer identities differ")
        for key in ("profile", "runtime", "hardware", "rendering"):
            if reference[key] != candidate[key]:
                raise ValueError(f"reference and candidate {key} differ")
        if (reference["packs"] != candidate["packs"] or
                list(reference["packs"]) != list(candidate["packs"])):
            raise ValueError("reference and candidate workloads differ")
        before, after = _scores(reference), _scores(candidate)
        result["scores"] = after
        for name, bound in acceptance.minimum_scores.items():
            value = after[name]["fraction"]
            checks.append({"kind": "task", "name": name, "value": value, "minimum": bound,
                           "status": "pass" if value >= bound else "fail",
                           **_paired_stats(before[name], after[name])})
        for name, tolerance in acceptance.maximum_regressions.items():
            loss = before[name]["fraction"] - after[name]["fraction"]
            # A floor reference cannot establish retention.
            measurable = before[name]["fraction"] > tolerance
            check = {"kind": "preservation", "name": name, "loss": loss,
                     "maximum": tolerance, "status": "unmeasured" if not measurable else
                     ("pass" if loss <= tolerance + 1e-12 else "fail")}
            stats = _paired_stats(before[name], after[name]) if measurable else {}
            check.update(stats)
            # Weight-0 monitor channels: report both arms' means
            # beside the acceptance metric so a span-convention loss is
            # decomposable from a factual one. Never consulted by any bound.
            monitor = {
                channel: {"reference": before[name]["monitor"][channel]["mean"],
                          "candidate": values["mean"]}
                for channel, values in after[name].get("monitor", {}).items()
                if channel in before[name].get("monitor", {})
            }
            if monitor:
                check["monitor"] = monitor
            if stats:
                # Freeze-time resolvability: a pass on a bound the
                # instrument cannot distinguish from churn is not a preservation
                # finding. A point fail keeps blocking — the ship-gate keeps its
                # conservative bias — and carries its exact p and CI, so a
                # marginal regression reads as marginal, never as certainty.
                #
                # **Direction-aware**: the rule consults the observed direction
                # before demoting. A pass with `losses == 0` regressed on no item
                # at all and stands at any bound — the same epistemic position as
                # item-identical arms, which are exempt too. Demoting it would
                # turn "regressed on nothing" into "preservation not established"
                # and flip exit 0 to exit 4.
                n = after[name]["n"]
                detectable = minimal_detectable_regression(
                    n, stats["discordant"], alpha=_ALPHA
                )
                check["bound_items"] = tolerance * n
                check["minimal_detectable_items"] = detectable
                if check["status"] == "pass" and not pass_is_resolvable(
                    bound_items=check["bound_items"],
                    detectable=detectable,
                    adverse_items=stats["losses"],
                ):
                    check["status"] = "unmeasured"
                    resolution = (
                        "no net regression of any size reaches significance at "
                        "this discordance"
                        if detectable is None
                        else f"the smallest net regression distinguishable from "
                             f"churn at alpha {_ALPHA} is {detectable} items"
                    )
                    check["reason"] = (
                        f"{name}: the declared tolerance permits a regression of "
                        f"{tolerance * n:g} of {n} items, but {stats['discordant']} "
                        f"items changed between the arms ({stats['losses']} of them "
                        f"regressions) and {resolution}; a pass this instrument "
                        f"cannot resolve is recorded as unmeasured, not as "
                        f"preservation"
                    )
            checks.append(check)
        for direction, table in (("maximum", acceptance.maximum_metrics),
                                 ("minimum", acceptance.minimum_metrics)):
            for name, bound in table.items():
                value = candidate["metrics"].get(name)
                measured = type(value) in (float, int) and math.isfinite(value) and value >= 0
                passed = measured and (value <= bound if direction == "maximum" else value >= bound)
                checks.append({"kind": "resource", "name": name, "value": value,
                               direction: bound, "status": "unmeasured" if not measured else
                               ("pass" if passed else "fail")})
        if acceptance.require_full_kl:
            checks.append({"kind": "full_kl", "status": "unmeasured",
                           "reason": "this runtime evaluator supplies completions, not full KL"})
    except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        result["reason"] = str(exc)
        return result
    states = {c["status"] for c in checks}
    result["status"] = ("not_qualified" if "fail" in states else
                        "indeterminate" if "unmeasured" in states else "qualified")
    return result

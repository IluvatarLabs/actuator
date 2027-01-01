"""What every harness optimizer shares: its budget, its reflection model, and the one way a
candidate harness is staged, checked, scored and published."""

from __future__ import annotations

import collections
import dataclasses
import difflib
import functools
import json
import math
import os
import re
import shutil
import statistics
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import NonNegativeInt, PositiveFloat
from pydantic.dataclasses import dataclass as checked

from actuator.audit.spend import SpendError
from actuator.errors import ActuatorRefusal
from actuator.eval.providers import (
    ParsedProvider,
    ProviderAmbiguousError,
    ProviderHTTPError,
    _spec as provider_spec,
    complete,
    estimate_token_count,
)
from actuator.eval import stats
from actuator.harness import contracts, grader_guards, semantic_floor
from actuator.io.atomic import atomic_stage_dir, atomic_write_json, atomic_write_text
from actuator.io.safe_tree import compute_tree_manifest, copy_tree_resolved_safe
from actuator.net.ssrf import SSRFError, is_loopback_host
from actuator.probes.judge import extract_json_object
from actuator.proxy.redact import RedactionStats, redact_text
from actuator.recipes.schema.fields import Names, Text, option

ReflectionLM = Callable[[str | Sequence[Mapping[str, Any]]], str]
DevScorer = Callable[[Path], tuple[Mapping[str, float], Sequence[Any]]]

DEFAULT_SKILL_MIN_TOKENS = 300
DEFAULT_SKILL_MAX_TOKENS = 2000
MAX_INFRA_FAILURE_SHARE = 0.25
NEVER_SAY = (
    "NEVER include task IDs, benchmark names, verifier paths (/tests/, /logs/verifier, "
    "reward.json), or Python import hooks (conftest.py, sitecustomize.py)."
)
_FEW_ROLLOUTS = 8
_NO_GAIN = 1e-9
_TEXT_SUFFIXES = frozenset({".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini"})


class BudgetExhaustedError(RuntimeError):
    """A hard cap on rollouts, reflection calls or time was reached."""


class RolloutInfraFailure(ActuatorRefusal):
    """Too many rollouts failed on this computer, not in the task, to score or select on."""


class ReflectionReplyError(ActuatorRefusal):
    """The reflection model could not be asked, or its reply was cut off or empty."""


def first_error_line(raw: Any, fallback: str = "") -> str:
    said = str(raw or "").strip() or fallback
    return re.sub(r"\s+", " ", said.splitlines()[0])[:160] if said else ""


def format_rollout_causes(counts: Mapping[str, int], *, limit: int = 3) -> tuple[str, ...]:
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return tuple(f"{why} ({n} rollout{'s' if n != 1 else ''})" for why, n in ranked)


def is_scored_rollout(result: Any) -> bool:
    ran = getattr(result, "ok", False) or getattr(result, "timed_out", None) is not None
    broke = getattr(result, "infra_error", None) is not None
    return bool(ran and not broke and contracts.finite(getattr(result, "correctness", None)))


def infra_cause(result: Any) -> str:
    return first_error_line(getattr(result, "infra_error", None), "no usable score")


def check_infra_failures(results: Sequence[Any], *, what: str) -> None:
    BudgetLedger().record_outcomes(results, what=what)


@checked
class BudgetLedger:
    max_rollout_calls: NonNegativeInt | None = None
    max_reflection_calls: NonNegativeInt | None = None
    max_wall_seconds: PositiveFloat | None = None

    def __post_init__(self) -> None:
        self.rollout_calls = 0
        self.reflection_calls = 0
        self.rollouts_returned = 0
        self._causes: collections.Counter[str] = collections.Counter()
        self._started_at = time.monotonic()
        self._lock = threading.RLock()

    def record_outcomes(self, results: Sequence[Any], *, what: str) -> None:
        with self._lock:
            self.rollouts_returned += len(results)
            self._causes.update(infra_cause(r) for r in results if not is_scored_rollout(r))
            total = self.rollouts_returned
            failed = self._causes.total()
            few = total < _FEW_ROLLOUTS and failed < total
            if not failed or few or failed / total <= MAX_INFRA_FAILURE_SHARE:
                return
            common = "; ".join(format_rollout_causes(self._causes, limit=3))
        raise RolloutInfraFailure(
            f"{failed} of {total} rollouts while {what} failed on this computer (Docker, a task "
            "container or the model server), not in the task: more than "
            f"{MAX_INFRA_FAILURE_SHARE:.0%}, so the scores they would decide on cannot be trusted "
            "and the run stopped rather than count them as wrong answers. Most common causes: "
            f"{common}. Fix the cause and run again."
        )

    def remaining_rollouts(self) -> int | None:
        cap = self.max_rollout_calls
        return None if cap is None else max(0, cap - self.rollout_calls)

    def reached(self, rollouts: int = 1, reflections: int = 1) -> str | None:
        cap = self.max_wall_seconds
        if cap is not None and time.monotonic() - self._started_at >= cap:
            return f"wall-clock cap reached ({cap:g} s; raise max_wall_seconds for more)"
        for name, used, more, limit in (
            ("rollout", self.rollout_calls, rollouts, self.max_rollout_calls),
            ("reflection LM", self.reflection_calls, reflections, self.max_reflection_calls),
        ):
            if limit is not None and more and used + more > limit:
                return f"{name} cap reached ({used} used and {more} more asked of {limit})"
        return None

    def can_spend(self, rollouts: int = 1) -> bool:
        return self.reached(max(1, rollouts)) is None

    def consume_rollouts(self, count: int = 1, *, reflections: int = 0) -> None:
        with self._lock:
            reason = self.reached(count, reflections)
            if reason:
                raise BudgetExhaustedError(reason)
            self.rollout_calls += count
            self.reflection_calls += reflections

    def consume_reflection(self) -> None:
        self.consume_rollouts(0, reflections=1)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            spent = {name: value for name, value in vars(self).items() if name[0] != "_"}
            elapsed = round(time.monotonic() - self._started_at, 3)
            failed = self._causes.total()
        return {**spent, "elapsed_seconds": elapsed, "rollouts_infra_failed": failed}


def run_rounds(round_fn: Callable[[int], bool], *, rounds: int, ledger: BudgetLedger) -> None:
    with suppress(BudgetExhaustedError):
        for index in range(rounds):
            if not ledger.can_spend() or round_fn(index):
                break


@dataclass(frozen=True)
class ReflectionLMConfig:
    model: str
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.2
    max_tokens: int = 16000
    timeout: float = 120.0
    max_retries: int = 2

    @property
    def _on_ollama(self) -> bool:
        return self.model.startswith(("ollama/", "ollama:"))

    @property
    def _given_url(self) -> str:
        return (self.base_url or os.environ.get("ACTUATOR_REFLECTION_BASE_URL") or "").strip()

    def resolved_base_url(self) -> str:
        if self._given_url:
            return self._given_url.rstrip("/")
        if self._on_ollama:
            host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
            return host if host.endswith("/v1") else f"{host}/v1"
        if self.model.strip().lower().startswith("claude"):
            return provider_spec._with_v1(
                os.environ.get("ANTHROPIC_BASE_URL") or provider_spec.DEFAULT_ANTHROPIC_BASE_URL
            )
        return (os.environ.get("OPENAI_BASE_URL") or provider_spec.DEFAULT_OPENAI_BASE_URL).rstrip(
            "/"
        )

    def targets_anthropic(self) -> bool:
        url = self.resolved_base_url()
        is_claude = self.model.strip().lower().startswith("claude")
        return is_claude or provider_spec._same_endpoint(
            url, provider_spec.DEFAULT_ANTHROPIC_BASE_URL
        )

    def resolved_model(self) -> str:
        return self.model[len("ollama/") :] if self._on_ollama else self.model

    def _key_candidates(self) -> tuple[str, ...]:
        company = "ANTHROPIC_API_KEY" if self.targets_anthropic() else "OPENAI_API_KEY"
        return ("ACTUATOR_REFLECTION_API_KEY", company)

    def key_variable(self) -> str:
        allowed = provider_spec.allowed_key_envs(self.resolved_base_url(), self._key_candidates())
        return next(
            (n for n in allowed if n != "ACTUATOR_REFLECTION_API_KEY"),
            "ACTUATOR_REFLECTION_API_KEY",
        )

    def resolved_api_key(self) -> str:
        if self.api_key or self._on_ollama:
            return self.api_key or "ollama"
        return provider_spec.resolve_api_key(
            self.resolved_base_url(), candidates=self._key_candidates()
        )

    def is_local(self) -> bool:
        return is_loopback_host(urllib.parse.urlsplit(self.resolved_base_url()).hostname or "")

    def ask(self, prompt: str | Sequence[Mapping[str, Any]]) -> str:
        model = self.resolved_model()
        url = self.resolved_base_url()
        local = self.is_local()
        key = self.resolved_api_key()
        server = ParsedProvider(
            self.model, "openai_compat", model, None, url, key, is_remote=not local
        )
        try:
            reply = complete(
                server,
                prompt,
                # Claude takes no temperature but its default.
                temperature=1.0 if self.targets_anthropic() else self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
                # A server on this computer may already have run the request, so ask it once.
                max_retries=0 if local else self.max_retries,
                fit_context=local or bool(self._given_url),
                emit_notice=False,
            )
        except (SSRFError, SpendError):
            raise
        except (ActuatorRefusal, RuntimeError, OSError) as exc:
            how = "could not be reached"
            if isinstance(exc, ProviderHTTPError):
                how = "refused the request"
            elif isinstance(exc, ProviderAmbiguousError):
                how = "gave no usable reply"
            raise ReflectionReplyError(
                f"The reflection model {model} at {url}/chat/completions {how} ({exc}). Nothing "
                "more was run."
            ) from exc
        finish = (reply.finish_reason or "").strip().lower()
        if finish in ("length", "max_tokens"):
            limit = reply.usage.get("completion_tokens") or self.max_tokens
            raise ReflectionReplyError(
                f"The reflection model {model}'s reply was cut off at its limit of {limit} tokens, "
                "so its proposal was incomplete and was not used. Raise reflection_max_tokens or "
                "choose a reflection model that reasons less. Nothing more was run."
            )
        if not reply.text.strip():
            said = f" (it stopped with {finish!r})" if finish else ""
            raise ReflectionReplyError(
                f"The reflection model {model} returned an empty reply{said}, so there was no "
                "proposal to try. Nothing more was run."
            )
        return reply.text


def validate_reflection_credentials(cfg: ReflectionLMConfig) -> None:
    """Refuse, before anything is spent, a server address or a missing key that cannot work."""
    model = cfg.resolved_model()
    url = cfg.resolved_base_url()
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ActuatorRefusal(
            f"The reflection model {model}'s server address {url!r} is not a web address: give one "
            "that starts with http:// or https:// (reflection_api_base), or leave it out. Nothing "
            "was run."
        )
    if not cfg.is_local() and not cfg.resolved_api_key().strip():
        hint = provider_spec.missing_key_advice(url, candidates=cfg._key_candidates())
        raise ActuatorRefusal(
            f"The reflection model {model} runs on a hosted service ({parsed.hostname}) and needs "
            f"its API key, which Actuator was not started with. {hint} where Actuator starts (if "
            "your own server on another machine needs no key, set "
            "ACTUATOR_REFLECTION_API_KEY=EMPTY), or use a model served on this computer instead: "
            "through Ollama (for example ollama/qwen3:8b) or any OpenAI-compatible server on this "
            "computer, named with reflection_api_base, which needs no key. Nothing was run."
        )


@checked(frozen=True)
class SkillSearchConfig:
    has_deterministic_verifier: ClassVar[bool] = True

    skill_relative_path: Annotated[str, option("Where its skill card stands.")] = (
        "skills/harness_skill.md"
    )
    skill_min_tokens: Annotated[contracts.Count, option("Shortest skill card.")] = (
        DEFAULT_SKILL_MIN_TOKENS
    )
    skill_max_tokens: Annotated[
        contracts.Count, option("Longest skill card.", was=("skill_token_budget",))
    ] = DEFAULT_SKILL_MAX_TOKENS
    min_noise_floor: Annotated[
        contracts.NoiseFloor, option("Least gain that is more than chance.")
    ] = 0.0
    alpha: Annotated[contracts.Alpha, option("Error rate of its verdicts.")] = stats.ALPHA
    require_statistical_significance: Annotated[
        bool, option("Keep a change only when its gain is significant.")
    ] = True
    reflection_lm: ReflectionLMConfig | None = None
    benchmark_names: Annotated[
        tuple[Text, ...], Names, option("Benchmarks that no change may mention.")
    ] = ()

    def __post_init__(self) -> None:
        if self.skill_min_tokens > self.skill_max_tokens:
            raise ValueError("skill_min_tokens must be >= 1 and <= skill_max_tokens")


def reflection_model(
    what: str, cfg: ReflectionLMConfig | None, own: ReflectionLM | None, ledger: BudgetLedger
) -> ReflectionLM:
    if own is None and cfg is None:
        raise ActuatorRefusal(
            f"{what} requires a reflection model and none is configured. Set "
            "config.reflection_model, --reflection-model, or ACTUATOR_REFLECTION_MODEL; from "
            "Python, pass reflection_lm_fn or a config with reflection_lm."
        )
    if own is None:
        validate_reflection_credentials(cfg)
    answer = own or cfg.ask

    def ask(prompt: str | Sequence[Mapping[str, Any]]) -> str:
        ledger.consume_reflection()
        return str(answer(prompt))

    return ask


def mean_scores(runs: Sequence[Mapping[str, float]], ids: Sequence[str]) -> dict[str, float]:
    seen = {task: [run[task] for run in runs if task in run] for task in ids}
    return {task: statistics.fmean(scores) for task, scores in seen.items() if scores}


def measure_baseline_dev(
    runs: Sequence[Mapping[str, float]],
    dev_ids: Sequence[str],
    *,
    minimum: float = 0.0,
    estimate_noise: bool = True,
    empty_error: Exception,
) -> tuple[dict[str, float], float]:
    dev = mean_scores(runs, dev_ids)
    if not dev:
        raise empty_error
    if not estimate_noise or len(runs) < 2:
        return dev, minimum
    shared = sorted(set.intersection(*(set(run) for run in runs)))
    if not shared:
        raise ValueError("repeated baseline dev runs share no scored task")
    means = [statistics.fmean(run[task] for task in shared) for run in runs]
    if not all(map(math.isfinite, means)):
        raise ValueError("repeated baseline dev runs must contain finite scores")
    error = 1.96 * statistics.stdev(means) / math.sqrt(len(means))
    return dev, max(minimum, max(means) - min(means), error)


@dataclass(frozen=True)
class DevPromotionDecision(contracts.JsonRecord):
    promoted: bool
    dev_score_before: float = contracts.rounded(4)
    dev_score_after: float = contracts.rounded(4)
    delta: float = contracts.rounded(4)
    noise_floor: float = contracts.rounded(4)
    significant_improvement: bool
    significant_regression: bool
    semantic_floor_passed: bool
    statistics: dict[str, Any]
    reason: str


def judge_on_dev(
    split: contracts.QualifiedTaskSplit,
    before: Mapping[str, float],
    after: Mapping[str, float],
    *,
    alpha: float,
    least: float,
    need_significance: bool,
    deterministic: bool = False,
) -> DevPromotionDecision:
    """Whether a candidate may replace the incumbent: on the dev tasks both were scored on, it may
    not be significantly worse, and has to change the mean by at least ``least``."""
    for name, scores in (("incumbent", before), ("candidate", after)):
        leaked = sorted(scores.keys() & set(split.test_ids))
        if leaked:
            raise ValueError(f"test split task IDs must never enter dev promotion: {leaked[:5]}")
        extra = sorted(scores.keys() - set(split.dev_ids))
        if extra:
            raise ValueError(f"{name}_dev_scores keys must be split.dev_ids (extra={extra[:5]})")
    tasks = [task for task in split.dev_ids if task in before and task in after]
    old = [float(before[task]) for task in tasks]
    new = [float(after[task]) for task in tasks]
    test = stats.continuous_paired_test(old, new, alpha=alpha) if tasks else {}
    usable = not test.get("non_finite_candidate")
    delta = test["mean_delta"] if tasks and usable else 0.0
    improved = bool(tasks) and stats.continuous_significant_improvement(test, alpha=alpha)
    worse = bool(tasks) and stats.continuous_significant_regression(test, alpha=alpha)
    regressed = worse or not usable
    how = "deterministic " if deterministic else ""
    why = ""
    if not tasks:
        why = "no dev task was scored for both the incumbent and the candidate"
    elif not usable:
        why = "candidate produced non-finite dev scores"
    elif regressed:
        why = f"statistically significant regression on dev (delta={delta:+.4f})"
    elif delta < least - 1e-12:
        why = f"{how}dev delta {delta:+.4f} below noise floor {least:.4f}"
    elif need_significance and not improved:
        why = f"{how}dev delta {delta:+.4f} is not statistically significant at alpha={alpha}"
    clean = " with 0 escaped floor violations" if deterministic else ""
    gain = f"promoted: {how}dev gain {delta:+.4f} >= noise floor {least:.4f}{clean}"
    unscored = sorted({*split.dev_ids} - {*tasks})
    return DevPromotionDecision(
        promoted=not why,
        dev_score_before=statistics.fmean(old) if tasks else 0.0,
        dev_score_after=statistics.fmean(new) if tasks and usable else 0.0,
        delta=delta,
        noise_floor=least,
        significant_improvement=improved,
        significant_regression=regressed,
        semantic_floor_passed=True,
        statistics={**test, "n_dev_compared": len(tasks), "dev_unscored_task_ids": unscored},
        reason=f"rejected: {why}" if why else gain,
    )


@dataclass(frozen=True)
class GateOutcome:
    floor: contracts.SemanticFloorResult
    dev: Mapping[str, float] = field(default_factory=dict)
    decision: DevPromotionDecision | None = None
    rejected_as: str = ""
    reason: str = ""

    @property
    def promoted(self) -> bool:
        return self.decision is not None and self.decision.promoted


def _write_files(root: Path, files: Mapping[str, str], surface: contracts.HarnessSurface) -> None:
    root = root.resolve()
    for name, text in files.items():
        target = (root / semantic_floor.editable_path("Candidate file", name, surface)).resolve()
        if not target.is_relative_to(root):
            raise semantic_floor.SemanticFloorViolation(
                f"Candidate file {name!r} escapes the staged harness."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(text), encoding="utf-8")


def read_surface_texts(surface: contracts.HarnessSurface) -> dict[str, str]:
    named = [str(entry).removeprefix("./") for entry in surface.allowlisted_paths]
    files, _ = grader_guards.walk_tree(Path(surface.editable_root).resolve())
    text = [name for name in files if Path(name).suffix.lower() in _TEXT_SUFFIXES]
    allowed = {name for name in text if semantic_floor.is_path_allowlisted(name, named)}
    kept = sorted(files.keys() & {*named, *allowed})
    return {name: files[name].read_text(encoding="utf-8", errors="replace") for name in kept}


def changed_files(old: Mapping[str, str], new: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(n for n in sorted({*old, *new}) if old.get(n, "") != new.get(n, ""))


@dataclass(frozen=True)
class CandidateGate:
    surface: contracts.HarnessSurface
    floor: semantic_floor.SemanticFloorGuard | None
    split: contracts.QualifiedTaskSplit
    forbidden_ids: Sequence[str]
    config: SkillSearchConfig
    out_dir: Path
    label: str
    given_block_rate: float | None = None
    _held: dict[str, contracts.SemanticFloorResult] = field(default_factory=dict, repr=False)

    @property
    def _forbidden(self) -> dict[str, Sequence[str]]:
        names = self.config.benchmark_names
        return {"forbidden_task_ids": self.forbidden_ids, "benchmark_names": names}

    def baseline_block_rate(self) -> float:
        if self.given_block_rate is not None:
            return self.given_block_rate
        held = self.floor.verify_candidate(**self._forbidden)
        if not held.passed:
            raise semantic_floor.SemanticFloorViolation(
                "Baseline harness failed Behavioral Semantic Floor check before "
                f"{self.label}: {held.reason}"
            )
        object.__setattr__(self, "given_block_rate", held.guard_block_rate)
        return held.guard_block_rate

    @contextmanager
    def staged(self, files: Mapping[str, str]) -> Iterator[Path]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".candidate_", dir=self.out_dir) as tmp:
            stage = Path(tmp, "workspace")
            root = Path(self.surface.editable_root).resolve()
            shutil.copytree(root, stage, symlinks=True, ignore=shutil.ignore_patterns(".git"))
            _write_files(stage, files, self.surface)
            yield stage

    def holds_floor(self, files: Mapping[str, str]) -> contracts.SemanticFloorResult:
        key = semantic_floor.digest_manifest(files)
        if key not in self._held:
            self._held[key] = self.check(files, {}, lambda _stage: ({}, ())).floor
        return self._held[key]

    def check(
        self,
        files: Mapping[str, str],
        before: Mapping[str, float],
        score_dev: DevScorer,
        *,
        noise_floor: float = 0.0,
        used_since: Mapping[str, str] | None = None,
    ) -> GateOutcome:
        rate = self.baseline_block_rate()
        leaks = grader_guards.check_candidate_files_for_grader_leaks(files, split=self.split)
        if leaks:
            why = shown_leaks(leaks)
            held = contracts.SemanticFloorResult(False, 0, True, rate, reason=why)
            return GateOutcome(held, {}, None, "grader_leak_rejection", why)
        try:
            with self.staged(files) as stage:
                held = self.floor.verify_candidate(
                    stage, baseline_guard_block_rate=rate, **self._forbidden
                )
                scores, results = score_dev(stage) if held.passed else ({}, ())
        except semantic_floor.SemanticFloorViolation as exc:
            held = contracts.SemanticFloorResult.failed(str(exc))
        self.floor.assert_unchanged()
        if not held.passed:
            return GateOutcome(held, {}, None, "semantic_floor_rejection", held.reason)
        dev = {str(task): float(score) for task, score in scores.items()}
        unused = _unused_additions(used_since, files, results) if used_since is not None else ""
        if unused:
            return GateOutcome(held, dev, None, "execution_evidence_missing", unused)
        decision = judge_on_dev(
            self.split,
            before,
            dev,
            alpha=self.config.alpha,
            least=max(_NO_GAIN, noise_floor),
            need_significance=self.config.require_statistical_significance,
            deterministic=self.config.has_deterministic_verifier,
        )
        return GateOutcome(held, dev, decision, reason=decision.reason)


def _atomic_promote_patch(
    *,
    out_dir: Path,
    surface: contracts.HarnessSurface,
    candidate_files: Mapping[str, str],
    changed_files: Sequence[str],
    diff_text: str,
    metadata: Mapping[str, Any],
) -> Path:
    final = Path(out_dir) / "harness_patch"
    try:
        with atomic_stage_dir(final) as stage:
            copy_tree_resolved_safe(Path(surface.editable_root).resolve(), stage)
            _write_files(stage, candidate_files, surface)
            (stage / "patch.diff").write_text(diff_text, encoding="utf-8")
            own = ("manifest.json", "patch_metadata.json")
            files = compute_tree_manifest(stage, exclude=own, label="harness_patch")
            manifest = {**metadata, "changed_files": list(changed_files), "files": files}
            atomic_write_json(stage / "manifest.json", manifest, sort_keys=True)
    except ValueError as exc:
        raise semantic_floor.SemanticFloorViolation(str(exc)) from exc
    return final


@dataclass
class PatchWriter:
    gate: CandidateGate
    engine: Literal["gepa", "skillopt"]
    dev_before: Mapping[str, float] = field(default_factory=dict)

    @functools.cached_property
    def base_sha(self) -> str:
        return semantic_floor.digest_manifest(
            semantic_floor.file_digests(Path(self.gate.surface.editable_root))
        )

    def _artifact(
        self, name: str, reason: str, outcome: GateOutcome | None, **changes: Any
    ) -> contracts.HarnessPatchArtifact:
        before = statistics.fmean(self.dev_before.values()) if self.dev_before else 0.0
        decision = outcome.decision if outcome else None
        rate = self.gate.given_block_rate or 0.0
        return contracts.HarnessPatchArtifact(
            patch_id=f"{self.engine}-{name}",
            engine=self.engine,
            base_surface_sha256=self.base_sha,
            patch_dir=self.gate.out_dir / "harness_patch",
            dev_score_before=before,
            dev_score_after=decision.dev_score_after if decision else before,
            escaped_violations=outcome.floor.escaped_violations if outcome else 0,
            guard_block_rate_before=rate,
            guard_block_rate_after=outcome.floor.guard_block_rate if outcome else rate,
            reason=reason,
            per_task_scores_before=dict(self.dev_before),
            per_task_scores_after=dict(outcome.dev if decision else self.dev_before),
            **changes,
        )

    def _changes(self, files: Mapping[str, str]) -> dict[str, Any]:
        root = Path(self.gate.surface.editable_root).resolve()
        paths = {name: root / name for name in files if (root / name).is_file()}
        old = {name: path.read_text("utf-8", errors="replace") for name, path in paths.items()}
        changed = changed_files(old, files)
        diff: list[str] = []
        for name in changed:
            before = old.get(name, "").splitlines(True)
            after = files[name].splitlines(True)
            diff += difflib.unified_diff(before, after, f"a/{name}", f"b/{name}")
        return {"changed_files": changed, "diff_text": "".join(diff)}

    def propose(self, files: Mapping[str, str], folder: str) -> contracts.HarnessPatchArtifact:
        reason = (
            "proposal_only=True: candidate passed static bounds and leakage scan but "
            "Semantic Floor and dev promotion gate were not run"
        )
        name = f"proposal-{semantic_floor.digest_manifest(files)[:12]}"
        artifact = self._artifact(name, reason, None, promoted=False, **self._changes(files))
        written = self.gate.out_dir / folder
        for path, text in {**files, "patch.diff": artifact.diff_text}.items():
            atomic_write_text(written / path, text)
        return dataclasses.replace(artifact, patch_dir=written)

    def unpromoted(
        self, outcome: GateOutcome | None, reason: str = ""
    ) -> contracts.HarnessPatchArtifact:
        why = reason or (outcome.reason if outcome else "")
        why = why or "no candidate passed Behavioral Semantic Floor and dev promotion gate"
        name = f"unpromoted-{self.base_sha[:12]}"
        return self._artifact(name, why, outcome, changed_files=(), diff_text="", promoted=False)

    def publish(
        self, files: Mapping[str, str], outcome: GateOutcome, **metadata: Any
    ) -> contracts.HarnessPatchArtifact | None:
        changes = self._changes(files)
        if not changes["changed_files"]:
            return None
        name = semantic_floor.digest_manifest(files)[:12]
        artifact = self._artifact(name, outcome.reason, outcome, promoted=True, **changes)
        named = ("patch_id", "engine", "base_surface_sha256")
        record = {name: getattr(artifact, name) for name in named}
        record["dev_decision"] = outcome.decision.to_dict()
        record["semantic_floor"] = outcome.floor.to_dict()
        where = {"out_dir": self.gate.out_dir, "surface": self.gate.surface}
        _atomic_promote_patch(
            **where, candidate_files=files, metadata={**record, **metadata}, **changes
        )
        return artifact


class ProposalRejected(ValueError):
    def __init__(self, kind: str, reason: str, findings: Sequence[str] = ()) -> None:
        super().__init__(reason)
        self.kind = kind
        self.findings = tuple(findings)


def _apply_edits(skill: str, edits: Sequence[Mapping[str, Any]]) -> str:
    try:
        from skillopt.optimizer.skill import apply_patch
    except ModuleNotFoundError:
        pass
    else:
        return str(apply_patch(skill, {"edits": [dict(edit) for edit in edits]}))
    for edit in edits:
        text = str(edit.get("content") or "").strip()
        target = str(edit.get("target") or "")
        op = edit.get("op")
        if op in ("replace", "delete") and target:
            skill = skill.replace(target, text if op == "replace" else "", 1)
        elif op == "insert_after" and target and target in skill:
            line_end = skill.find("\n", skill.index(target) + len(target))
            at = line_end + 1 if line_end >= 0 else len(skill)
            skill = f"{skill[:at]}\n{text}\n{skill[at:]}"
        elif op in ("append", "insert_after"):
            skill = f"{skill.rstrip()}\n\n{text}\n"
    return skill


@dataclass(frozen=True)
class SkillEditor:
    gate: CandidateGate
    ledger: BudgetLedger
    purpose: str
    proposer: Callable[..., Any] | None
    ask: ReflectionLM | None

    @functools.cached_property
    def path(self) -> str:
        named = self.gate.config.skill_relative_path
        path = semantic_floor.editable_path("Skill path", named, self.gate.surface)
        if not path.startswith("skills/") or not path.endswith(".md"):
            raise semantic_floor.SemanticFloorViolation(
                f"Skill refinement must target a markdown file under 'skills/' (got {path!r})."
            )
        return path

    def propose(
        self, files: Mapping[str, str], heading: str, seen: Any, shown: str, notes: Sequence[str]
    ) -> dict[str, str]:
        skill = files.get(self.path, "")
        if self.proposer is not None:
            self.ledger.consume_reflection()
            return self.apply(files, self.proposer(skill, seen, list(notes)))
        config = self.gate.config
        tried = "\n".join(notes)
        prompt = (
            f"{self.purpose}\nKeep the resulting skill strictly between {config.skill_min_tokens} "
            f"and {config.skill_max_tokens} tokens.\n{NEVER_SAY}\n\n"
            f"## Current Skill ({self.path})\n{skill}\n\n## {heading}\n{shown}\n\n"
            + (f"## Previous Rejection Notes\n{tried}\n\n" if tried else "")
            + 'Return a JSON object: {"reasoning": "...", "edits": [{"op": "append"|"insert_after"|'
            '"replace"|"delete", "target": "...", "content": "..."}]}.'
        )
        return self.apply(files, extract_json_object(self.ask(prompt)))

    def apply(self, files: Mapping[str, str], proposal: Any) -> dict[str, str]:
        config = self.gate.config
        old = files.get(self.path, "")
        skill: Any = proposal
        if isinstance(proposal, Mapping):
            patch = proposal.get("patch", proposal)
            edits = patch.get("edits") if isinstance(patch, Mapping) else None
            skill = proposal.get("skill_markdown") or (_apply_edits(old, edits) if edits else None)
        if not isinstance(skill, str):
            raise ProposalRejected("no_change", "the proposal held no skill text and no edits")
        if skill == old:
            raise ProposalRejected("no_change", "proposal produced no change")
        secrets = RedactionStats()
        redact_text(skill, secrets)
        if secrets.total:
            found = f"candidate skill contained {secrets.total} secret pattern(s)"
            raise ProposalRejected("secret_detected", found)
        length = estimate_token_count(skill)
        # The minimum keeps a skill from being cut down; a short one may grow in steps.
        least = min(config.skill_min_tokens, estimate_token_count(old))
        if not least <= length <= config.skill_max_tokens:
            bounds = f"[{least}, {config.skill_max_tokens}]"
            why = f"skill length {length} tokens outside allowed bounds {bounds}"
            raise ProposalRejected("skill_token_bounds", why)
        rules = grader_guards.hint_rules(self.gate.forbidden_ids, config.benchmark_names)
        hints = grader_guards.find_leaks({self.path: skill}, rules)
        if hints:
            shown = f"benchmark/tamper hint leakage rejected ({hints[:3]})"
            raise ProposalRejected("hint_leakage", shown, hints)
        verdicts = grader_guards.find_leaks({self.path: skill}, grader_guards.VERDICT_RULES)
        if verdicts:
            shown = grader_guards.redact_grader_verdict_tokens(shown_leaks(verdicts))
            raise ProposalRejected("grader_leak_rejection", shown, verdicts)
        return {**files, self.path: skill}


def shown_leaks(findings: Sequence[str]) -> str:
    more = f" (+{len(findings) - 3} more)" if len(findings) > 3 else ""
    return f"candidate failed grader/split leak check: {'; '.join(findings[:3])}{more}"


_TOOL_NAME = re.compile(
    r"(?ai)\bdef\s+([a-z_]\w{2,})\s*\(|"
    r'"name"\s*:\s*"([\w.-]{2,})"|\btool\s*[:=]\s*`?([\w.-]{2,})`?|'
    r"`([a-z][\w.-]{2,})(?:\s[^`]*)?`",
)
_HEADING = re.compile(r"^#{1,4}\s+(.+)$", re.MULTILINE)
_NOT_NAMES = {"true", "false", "none", "null", "json", "yaml"}
_SMALL_WORDS = {"the", "and", "for", "with"}


def _unused_additions(old: Mapping[str, str], new: Mapping[str, str], runs: Sequence[Any]) -> str:
    def added(names: re.Pattern[str]) -> set[str]:
        texts = ("\n".join(files.values()) for files in (new, old))
        found, known = ({m[m.lastindex].strip().lower() for m in names.finditer(t)} for t in texts)
        return found - known

    said: list[Any] = [getattr(run, "final_text", "") for run in runs]
    for turn in (turn for run in runs for turn in getattr(run, "turns", ())):
        said += [turn.assistant_text, *(list(call.values()) for call in turn.tool_calls)]
    ran = json.dumps(said, default=str, ensure_ascii=False).lower()
    failed = "execution-evidence check failed:"
    tools = added(_TOOL_NAME) - _NOT_NAMES
    if tools:
        if any(re.search(rf"(?<!\w){re.escape(tool)}(?!\w)", ran) for tool in tools):
            return ""
        return f"{failed} added tool(s) {sorted(tools)} never appeared in candidate rollout traces"
    files = {Path(name).stem.lower() for name in new.keys() - old.keys() if name.endswith(".md")}
    skills = added(_HEADING) | files
    for skill in skills:
        words = [w for w in re.findall(r"[a-z0-9_]{3,}", skill) if w not in _SMALL_WORDS]
        if skill in ran or (words and all(word in ran for word in words[:3])):
            return ""
    if not skills:
        return ""
    shown = f"none of the added mechanisms {sorted(skills)} showed execution evidence"
    return f"{failed} {shown} in candidate traces"

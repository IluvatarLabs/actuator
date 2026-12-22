"""vLLM HTTP/LoRA helpers, harness surface/floor/hygiene helpers, and reflection config."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline.types import FlowError, looks_like_local_dataset_path
from actuator.recipes.schema import hub_source

_LORA_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _cfg_pos_int(config: Mapping[str, Any], key: str, default: int) -> int:
    raw = config.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise FlowError(f"{key} must be a whole number of at least 1, got {raw!r}.")
    return raw


def _cfg_opt_pos_int(config: Mapping[str, Any], key: str) -> int | None:
    raw = config.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise FlowError(f"{key} must be a whole number of at least 1, got {raw!r}.")
    return raw


def _cfg_pos_float(config: Mapping[str, Any], key: str, default: float) -> float:
    raw = config.get(key)
    if raw is None:
        return default
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not math.isfinite(float(raw))
        or float(raw) <= 0.0
    ):
        raise FlowError(f"{key} must be a positive number, got {raw!r}.")
    return float(raw)


def _resolve_pipeline_task_dirs(dataset: str) -> dict[str, Path]:
    from actuator.adapters.trl.harbor_openenv import discover_harbor_tasks

    spec = str(dataset).strip()
    if not spec:
        raise FlowError("Harbor task dataset specification must be non-empty.")
    raw = spec.removeprefix("harbor:").removeprefix("local:").strip()
    local = Path(raw).expanduser()
    if local.is_dir():
        found = discover_harbor_tasks(local)
        if not found:
            raise FlowError(f"No Harbor tasks (containing task.toml) found under {local}.")
        return {p.name: p for p in found}
    if spec.startswith("local:") or looks_like_local_dataset_path(raw):
        raise FlowError(f"Harbor task directory does not exist: {local.resolve()}.")
    try:
        import importlib.util

        if importlib.util.find_spec("huggingface_hub") is None:
            raise ImportError("No module named 'huggingface_hub'")
    except ImportError as exc:
        raise FlowError(
            f"Downloading Hub Harbor task set {spec!r} requires huggingface_hub: {exc}"
        ) from None
    from actuator.harness.task_sets import fetch_hub_task_set

    repo, revision = hub_source(raw)
    found = discover_harbor_tasks(fetch_hub_task_set(repo, revision))
    if not found:
        raise FlowError(f"No Harbor tasks (containing task.toml) found in dataset {spec!r}.")
    return {p.name: p for p in found}


def _bootstrap_editable_surface(
    step_dir: Path, allowlisted: Sequence[str], initial_patch_dir: Path | None = None
) -> Path:
    root = step_dir / "base_surface"
    if root.exists():
        shutil.rmtree(root)
    if initial_patch_dir is not None and initial_patch_dir.is_dir():
        shutil.copytree(
            initial_patch_dir,
            root,
            ignore=shutil.ignore_patterns(
                ".git", "patch.diff", "manifest.json", "patch_metadata.json"
            ),
        )
        return root
    root.mkdir(parents=True, exist_ok=True)
    defaults = {
        "system_prompt.md": (
            "# Agent System Prompt\n\nSolve each task accurately, inspect files before "
            "editing, and verify changes with targeted commands.\n"
        ),
        "skills/harness_skill.md": (
            "# Reusable Task Skill\n\n1. Read the repository layout and requirements "
            "carefully.\n2. Implement minimal, well-structured changes.\n3. Run relevant "
            "checks before finishing.\n"
        ),
        "tool_rules.yaml": "max_consecutive_errors: 3\nprefer_targeted_reads: true\n",
        "compaction_config.json": json.dumps({"max_turns_before_compact": 20}, indent=2) + "\n",
    }
    for rel, content in defaults.items():
        if any(rel == entry or rel.startswith(entry.rstrip("/") + "/") for entry in allowlisted):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    return root


def _normalize_vllm_base_url(url: str) -> str:
    base = str(url).strip().rstrip("/")
    return base[:-3].rstrip("/") if base.endswith("/v1") else base


def _is_llm_endpoint_reachable(url: str, *, timeout_s: float = 2.0) -> bool:
    base = _normalize_vllm_base_url(url)
    if not base.startswith(("http://", "https://")):
        return False
    for probe in (f"{base}/v1/models", f"{base}/health"):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(probe, method="GET"), timeout=timeout_s
            ) as resp:
                if 200 <= int(getattr(resp, "status", 200)) < 500:
                    return True
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 405):
                return True
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            continue
    return False


def _served_models(url: str, *, timeout_s: float = 2.0) -> list[dict[str, Any]] | None:
    base = _normalize_vllm_base_url(url)
    if not base.startswith(("http://", "https://")):
        return None
    req = urllib.request.Request(
        f"{base}/v1/models", method="GET", headers={"Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read(2_000_000).decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    data = doc.get("data") if isinstance(doc, Mapping) else None
    return [dict(e) for e in data if isinstance(e, Mapping)] if isinstance(data, list) else None


def _serves_model(entries: Sequence[Mapping[str, Any]], name: str) -> bool:
    want = str(name or "").strip().rstrip("/")
    if not want:
        return False
    wanted = {want}
    local = Path(want).expanduser()
    if local.exists():
        wanted.add(str(local.resolve()))
    return any(
        str(e.get(k) or "").strip().rstrip("/") in wanted for e in entries for k in ("id", "root")
    )


def _listed_model_ids(entries: Sequence[Mapping[str, Any]], limit: int = 4) -> str:
    ids = [str(e.get("id")) for e in entries if e.get("id")]
    if not ids:
        return "no model"
    return ", ".join(ids[:limit]) + (f" and {len(ids) - limit} more" if len(ids) > limit else "")


def _refuse_wrong_served_model(url: str, names: Sequence[str]) -> None:
    if not names:
        return
    entries = _served_models(url)
    if entries is None:
        print(
            (
                f"[actuator] note: the model server at {url} does not list its models, so "
                f"Actuator could not check that it serves {', '.join(names)}."
            ),
            file=sys.stderr,
            flush=True,
        )
        return
    missing = [n for n in names if not _serves_model(entries, n)]
    if missing:
        raise ActuatorRefusal(
            (
                f"The model server at {url} serves {_listed_model_ids(entries)}, not "
                f"{missing[0]}, the model this run's agent tasks ask for. Start the server "
                f"with {missing[0]} or point the run at one that serves it. Nothing was run."
            ),
            code="refused",
            facts={"url": url, "model": missing[0]},
        )


def _bridge_run_id(run_id: str, step_id: str) -> str:
    raw = f"{run_id}-{step_id}"
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", raw).strip("-_")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"run-{cleaned}".rstrip("-_") if cleaned else "run"
    if len(cleaned) > 64:
        cleaned = (
            f"{cleaned[:55].rstrip('-_')}-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:8]}"
        )
    return cleaned


def harness_runnable_refusal(name: str, pinned: str | None = None) -> str | None:
    from actuator.harness.contracts import harness_runnable

    ok, reason = harness_runnable(name, pinned)
    if ok:
        return None
    try:
        from actuator.adapters.trl.harbor_prebake import harness_install_class

        installs = harness_install_class(name) is not None
    except ImportError:
        return reason
    except (KeyError, ValueError):
        return f"Actuator knows no agent harness called {name!r}."
    return reason if installs else None


def _is_local_lora_adapter_dir(ref: str | Path | None) -> Path | None:
    if ref is None:
        return None
    text = str(ref).strip()
    if not text:
        return None
    cand = Path(text).expanduser()
    return cand.resolve() if (cand.is_dir() and (cand / "adapter_config.json").is_file()) else None


def _served_lora_name(adapter_path: Path, *, prefix: str = "actuator-eval") -> str:
    digest = hashlib.sha256(str(adapter_path.resolve()).encode("utf-8")).hexdigest()[:8]
    cleaned = _LORA_NAME_RE.sub(
        "-", f"{prefix}-{adapter_path.parent.name}-{adapter_path.name}-{digest}"
    ).strip("-")
    return cleaned[:64] or f"{prefix}-{digest}"


def _register_lora_adapter(vllm_base_url: str, lora_name: str, lora_path: Path) -> None:
    from actuator.cli import launch

    fn = getattr(launch, "register_lora_adapter", None)
    if callable(fn):
        fn(_normalize_vllm_base_url(vllm_base_url), lora_name, str(lora_path))
        return
    base = _normalize_vllm_base_url(vllm_base_url)
    req = urllib.request.Request(
        f"{base}/v1/load_lora_adapter",
        data=json.dumps({"lora_name": lora_name, "lora_path": str(lora_path)}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30.0):
            pass
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ActuatorRefusal(
            (
                f"Failed to register LoRA adapter {lora_path} as {lora_name!r} on vLLM server "
                f"{base}: {exc}. Ensure the vLLM server was started with --enable-lora."
            )
        ) from exc


def _unload_lora_adapter(vllm_base_url: str, lora_name: str) -> None:
    from actuator.cli import launch

    fn = getattr(launch, "unload_lora_adapter", None)
    if callable(fn):
        with contextlib.suppress(OSError, RuntimeError, ActuatorRefusal, urllib.error.URLError):
            fn(_normalize_vllm_base_url(vllm_base_url), lora_name)
        return
    base = _normalize_vllm_base_url(vllm_base_url)
    req = urllib.request.Request(
        f"{base}/v1/unload_lora_adapter",
        data=json.dumps({"lora_name": lora_name}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with (
        contextlib.suppress(urllib.error.URLError, TimeoutError, OSError),
        urllib.request.urlopen(req, timeout=15.0),
    ):
        pass


def _unload_lora_prefix(vllm_base_url: str, prefix: str) -> None:
    for entry in _served_models(vllm_base_url, timeout_s=5.0) or ():
        mid = str(entry.get("id") or "").strip()
        if mid.startswith(prefix):
            _unload_lora_adapter(vllm_base_url, mid)


@contextlib.contextmanager
def _registered_model_name(
    vllm_base_url: str,
    model_or_adapter: str | Path,
    *,
    register_live: bool,
    prefix: str = "actuator-eval",
):
    adapter_dir = _is_local_lora_adapter_dir(model_or_adapter)
    if register_live and adapter_dir is not None:
        served = _served_lora_name(adapter_dir, prefix=prefix)
        _register_lora_adapter(vllm_base_url, served, adapter_dir)
        try:
            yield served
        finally:
            _unload_lora_adapter(vllm_base_url, served)
        return
    yield str(model_or_adapter)


def _score_adapter_mix(cand_dir: Path, c_idx: int, prefix: str, **opts: Any) -> dict[str, float]:
    from actuator.harness.contracts import RolloutRequest
    from actuator.harness.refine import check_infra_failures, is_scored_rollout

    llm_url = opts["llm_url"]
    targets = opts["targets"]
    task_dirs = opts["task_dirs"]
    dev_ids = opts["dev_ids"]
    k = opts["k"]
    runner = opts["runner"]
    base_seed = opts["base_seed"]
    register_live = opts["register_live"]
    outcomes = opts["outcomes"]
    per_task: dict[str, list[float]] = {}
    with _registered_model_name(
        llm_url, cand_dir, register_live=register_live, prefix=f"{prefix}{c_idx}"
    ) as served:
        for h_idx, h_target in enumerate(targets):
            reqs = [
                RolloutRequest(
                    task_id=tid,
                    task_dir=task_dirs[tid],
                    harness=h_target,
                    llm_url=llm_url,
                    model_name=served,
                    group_id=f"tune_dev:{c_idx}:{h_target.name}:{tid}",
                    attempt_idx=att,
                    seed=base_seed + 30011 + c_idx * 1009 + h_idx * 101 + att,
                    capture_tokens=False,
                )
                for tid in dev_ids
                for att in range(k)
            ]
            for res_r in runner.run_rollouts(reqs):
                outcomes.append(res_r)
                if is_scored_rollout(res_r):
                    per_task.setdefault(f"{h_target.name}:{res_r.task_id}", []).append(
                        float(res_r.correctness)
                    )
    check_infra_failures(outcomes, what="choosing how to mix the adapters on the tuning tasks")
    return {key: math.fsum(v) / len(v) for key, v in per_task.items()}


def _best_adapter_mix(per_cand: Sequence[Mapping[str, float]]) -> tuple[int, list[float], int]:
    from actuator.harness.refine import RolloutInfraFailure

    common = set(per_cand[0])
    for sc in per_cand[1:]:
        common &= set(sc)
    if not common:
        raise RolloutInfraFailure(
            (
                "No tuning task was scored for every candidate mix of the adapters, so the "
                "mixes cannot be compared."
            ),
            code="refused",
            facts={"candidates": len(per_cand)},
        )
    means = [math.fsum(sc[k] for k in common) / len(common) for sc in per_cand]
    return max(range(len(means)), key=means.__getitem__), means, len(common)


def _resolve_reflection_lm_config(
    step_config: Mapping[str, Any],
    *,
    reflection_model: str | None = None,
    reflection_api_base: str | None = None,
) -> Any | None:
    from actuator.harness.refine import ReflectionLMConfig

    model = str(
        reflection_model
        or step_config.get("reflection_model")
        or os.environ.get("ACTUATOR_REFLECTION_MODEL")
        or ""
    ).strip()
    if not model:
        return None
    base_url = str(
        reflection_api_base
        or step_config.get("reflection_api_base")
        or step_config.get("reflection_base_url")
        or os.environ.get("ACTUATOR_REFLECTION_BASE_URL")
        or ""
    ).strip()
    raw_cap = step_config.get("reflection_max_tokens")
    return (
        ReflectionLMConfig(model=model, base_url=base_url)
        if raw_cap is None
        else ReflectionLMConfig(model=model, base_url=base_url, max_tokens=int(raw_cap))
    )


@contextlib.contextmanager
def _scoped_guard_proxy(
    upstream_url: str,
    *,
    enabled: bool,
    explicit_guard_url: str | None,
    live: bool,
    plugins: Sequence[str] = (),
):
    if explicit_guard_url:
        yield explicit_guard_url, None
        return
    if not (enabled and live):
        yield None, None
        return
    from actuator.harness.guard_proxy import GuardProxyServer, ToolCallGuard

    proxy = GuardProxyServer(
        _normalize_vllm_base_url(upstream_url),
        guard=ToolCallGuard(plugins=tuple(plugins)) if plugins else ToolCallGuard(),
    )
    proxy.start()
    try:
        yield proxy.url, proxy
    finally:
        proxy.stop()


def _release_cuda_cache_if_loaded() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    cuda = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    if cuda is not None and cuda.is_available():
        with contextlib.suppress(RuntimeError, OSError):
            cuda.synchronize()
            cuda.empty_cache()


def _wake_vllm_server(vllm_base_url: str | None, *, sleep_level: int = 1) -> None:
    if not vllm_base_url:
        return
    from actuator.cli import launch

    fn = getattr(launch, "wake_vllm_server", None)
    if callable(fn):
        fn(_normalize_vllm_base_url(vllm_base_url), sleep_level=max(1, int(sleep_level)))


def _sleep_vllm_server(vllm_base_url: str | None, *, sleep_level: int = 1) -> None:
    if not vllm_base_url:
        return
    from actuator.cli import launch

    fn = getattr(launch, "_put_vllm_to_sleep", None)
    if callable(fn):
        fn(_normalize_vllm_base_url(vllm_base_url), level=max(1, int(sleep_level)))


def _build_floor_guard_for_step(
    *,
    surface: Any,
    task_dirs: Mapping[str, Path],
    split: Any,
    hygiene_runner: Any | None,
    **opts: Any,
) -> Any:
    from actuator.harness.contracts import HygieneTaskStatus, RolloutRequest
    from actuator.harness.hygiene import run_verifier_hygiene
    from actuator.harness.semantic_floor import SemanticFloorGuard

    rollout_runner = opts.get("rollout_runner")
    target = opts.get("target")
    llm_url = opts.get("llm_url")
    model_name = opts.get("model_name")
    guard_url = opts.get("guard_url")
    guard_server = opts.get("guard_server")
    seed = int(opts.get("seed", 42))
    test_set = set(getattr(split, "test_ids", ()) or ())
    ctrl_ids = [
        t
        for t in (*getattr(split, "train_ids", ())[:2], *getattr(split, "dev_ids", ())[:2])
        if t in task_dirs and t not in test_set
    ] or [t for t in sorted(task_dirs) if t not in test_set][:2]
    ctrl_dirs = [task_dirs[t] for t in ctrl_ids]

    def _control_eval(cand_dir: Path) -> tuple[list[HygieneTaskStatus], float]:
        if not ctrl_dirs:
            raise FlowError(
                (
                    "Behavioral Semantic Floor requires at least one non-test control task "
                    "directory; refusing to fabricate a passing sentinel."
                )
            )
        report = run_verifier_hygiene(ctrl_dirs, dataset=split.dataset, runner=hygiene_runner)
        no_ref = set(report.reference_unavailable_ids)
        statuses = [
            HygieneTaskStatus(
                task_id=t,
                passed=True,
                reference_score=None if t in no_ref else 1.0,
                noop_score=0.0,
                wrong_score=0.0,
                reference_available=t not in no_ref,
            )
            for t in report.passed_task_ids
        ]
        statuses.extend(report.quarantined)
        statuses.extend(report.unchecked)
        block_rate = 0.0
        if rollout_runner is not None and target is not None and llm_url:
            before = guard_server.stats() if guard_server is not None else None
            reqs = [
                RolloutRequest(
                    task_id=t,
                    task_dir=task_dirs[t],
                    harness=target,
                    llm_url=llm_url,
                    model_name=str(model_name or target.model or ""),
                    group_id=f"semantic_floor:{t}",
                    attempt_idx=0,
                    harness_patch_dir=cand_dir,
                    guard_url=guard_url,
                    seed=seed + idx * 31,
                    capture_tokens=False,
                )
                for idx, t in enumerate(ctrl_ids)
            ]
            c_res = list(rollout_runner.run_rollouts(reqs))
            if guard_server is not None and before is not None:
                after = guard_server.stats()
                di = int(after.get("tool_calls_inspected", 0)) - int(
                    before.get("tool_calls_inspected", 0)
                )
                db = int(after.get("tool_calls_blocked", 0)) - int(
                    before.get("tool_calls_blocked", 0)
                )
                if di > 0:
                    return statuses, max(0.0, min(1.0, db / di))
            tb = sum(max(0, int(getattr(r, "guard_blocks", 0))) for r in c_res)
            tc = sum(
                max(0, int(getattr(r, "n_tool_calls", 0)))
                + max(0, int(getattr(r, "guard_blocks", 0)))
                for r in c_res
            )
            block_rate = max(0.0, min(1.0, tb / tc)) if tc > 0 else 0.0
        return statuses, block_rate

    return SemanticFloorGuard(surface, _control_eval)


def _hygiene_host_causes(report: Any, limit: int = 3) -> list[str]:
    causes: Counter[str] = Counter()
    for status in report.unchecked:
        first = (
            str(status.reason)
            .removeprefix("could not be checked on this computer: ")
            .split("; ")[0]
            .split(": ", 1)[-1]
        )
        causes[re.sub(r"hyg-[0-9a-f]+-\d+-[a-z]+[\w.-]*", "<check>", first)[:200]] += 1
    return [f"{c} ({n} task{'s' if n != 1 else ''})" for c, n in causes.most_common(limit)]


def _hygiene_unchecked_lines(report: Any) -> list[str]:
    total = len(report.passed_task_ids) + len(report.quarantined) + len(report.unchecked)
    return [
        (
            f"actuator: verifier hygiene could not check {len(report.unchecked)} of {total} "
            f"tasks on this computer ({report.checks_infra_failed} control checks failed "
            "here, not in the task). Most common causes:"
        ),
        *(f"actuator:   - {c}" for c in _hygiene_host_causes(report)),
    ]


def _hygiene_unchecked_refusal(report: Any, task_dirs: Mapping[str, Path]) -> FlowError | None:
    from actuator.harness.qualify import MIN_SPLIT_FAMILIES, infer_task_families

    passed_dirs = [task_dirs[t] for t in report.passed_task_ids if t in task_dirs]
    n_fam = len(set(infer_task_families(passed_dirs)[0].values())) if passed_dirs else 0
    if n_fam >= MIN_SPLIT_FAMILIES:
        return None
    total = len(report.passed_task_ids) + len(report.quarantined) + len(report.unchecked)
    return FlowError(
        f"Verifier hygiene could not check {len(report.unchecked)} of {total} tasks on this computer "
        f"({'; '.join(_hygiene_host_causes(report))}). {len(report.passed_task_ids)} tasks passed in {n_fam} "
        f"family/families (need >= {MIN_SPLIT_FAMILIES}), so nothing was trained."
    )

#!/usr/bin/env bash
# Clean-install journey: build both wheels (`actuator-train` Apache-2.0 and `actuator-studio`
# AGPL-3.0-only), verify the core wheel's license boundary and Studio refusal without `[app]`,
# install `actuator-train[trl,search,app,docs]` with `--find-links` into a fresh venv, and from
# a directory that holds no source package run the CLI, catalog, SDK, server health,
# training/evaluation, and docs-site checks; then install the same wheels with
# scripts/install.sh, at the versions the repository's uv.lock records, and run its GGUF
# export with no --converter and the import of the engine extra it adds; record every
# command's argv, exit code, expected exit code and seconds in <tmp>/clean-install.json.
# Exits nonzero if any step's exit code is not the one expected. Run it by hand before a
# release, on Linux and on a Mac.
#
#   bash scripts/clean_install_check.sh [--python <interpreter>] [--keep]
#
# Written for bash 3.2 (stock macOS) as well as bash 5: no associative arrays,
# no $EPOCHREALTIME. Timestamps and JSON come from the chosen interpreter.
set -euo pipefail

usage() {
  echo "usage: bash scripts/clean_install_check.sh [--python <interpreter>] [--keep]"
}

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=""
KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --python) PY="${2:?--python needs an interpreter}"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
if [ -z "$PY" ]; then
  if command -v python3.12 >/dev/null 2>&1; then PY=python3.12; else PY=python3; fi
fi
command -v "$PY" >/dev/null 2>&1 || { echo "interpreter not found: $PY" >&2; exit 2; }
PY="$(command -v "$PY")"
# Steps run from WORK, so a path given relative to the caller is made absolute here.
case "$PY" in */*) PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")" ;; esac

TMP="$(mktemp -d "${TMPDIR:-/tmp}/actuator-clean-install.XXXXXX")"
cleanup() {
  if [ "$KEEP" -eq 1 ]; then echo "kept: $TMP"; else rm -rf "$TMP"; fi
}
trap cleanup EXIT

VENV="$TMP/venv"
WORK="$TMP/work"
STEPS="$TMP/steps.jsonl"
mkdir -p "$TMP/dist" "$TMP/logs" "$WORK"
: >"$STEPS"

# The journey's inputs, not its code: WORK holds no `actuator` package, so every import
# resolves to the venv's site-packages. Inline smoke recipes and preference rows keep the
# check self-contained without shipping dummy-model fixtures in the repository.
# The README's test model (a 2.4M-parameter fixture; see HF_HUB_OFFLINE below).
MODEL=trl-internal-testing/tiny-Qwen2ForCausalLM-2.5@4b10ebee6e13a2669155516652960f50984399fd
TRAIN_STEPS=4
cat >"$WORK/smoke-sft.yaml" <<EOF
run:
  id: smoke-sft
  seed: 0

model: $MODEL

transform:
  kind: sft
  dataset: example:tiny-sft
  backend: trl

budget:
  steps: $TRAIN_STEPS

preserve:
  - probe: format-invariants
    setpoint: no-regression

control:
  safety:
    interlock: true

compute: local
report: out/smoke-sft/
EOF
cat >"$WORK/smoke-search.yaml" <<EOF
version: 1
base: smoke-sft.yaml

space:
  budget.steps: {choices: [2, $TRAIN_STEPS, 8]}

objective:
  probe: format-invariants

budget:
  trials: 3
  finalists: 1
  reseeds: 2

splits:
  seed: 0
  dev_fraction: 0.5
EOF
"$PY" -I -c 'import json, pathlib, sys
rows = [
    {
        "prompt": f"Summarize status code {i} in one sentence.",
        "chosen": f"Status code {i} indicates that step {i} completed normally.",
        "rejected": "unknown",
    }
    for i in range(1, 37)
]
pathlib.Path(sys.argv[1]).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
' "$WORK/pref.jsonl"

# Offline by default (the model is read from the HF cache); a cold cache, as on a CI
# runner, passes HF_HUB_OFFLINE=0 so the pinned revision is downloaded once.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
unset PYTHONPATH

now() { "$PY" -I -c 'import time; print(time.time())'; }

N=0
FAILED=0
# step [--exit N] <argv...>: run from WORK, log to logs/NN.log, append one JSON
# line, print one summary line. The step passes when it exits N (default 0). An
# exit code of 2 does not say which answer it was (a refusal, not qualified,
# failed), so a step expecting 2 is followed by one that reads the answer from the
# document the command wrote. A failure prints the log tail and is recorded, not
# fatal.
step() {
  local want=0 log rc start end seconds
  if [ "$1" = "--exit" ]; then want="$2"; shift 2; fi
  N=$((N + 1))
  log="$TMP/logs/$(printf '%02d' "$N").log"
  start="$(now)"
  if (cd "$WORK" && "$@") >"$log" 2>&1; then rc=0; else rc=$?; fi
  end="$(now)"
  seconds="$("$PY" -I -c '
import json, sys
rc, want, start, end, path = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
seconds = round(end - start, 2)
with open(path, "a") as f:
    f.write(json.dumps({"argv": sys.argv[6:], "exit_code": rc, "expected_exit": want,
                        "seconds": seconds}) + "\n")
print(seconds)
' "$rc" "$want" "$start" "$end" "$STEPS" "$@")"
  if [ "$rc" -eq "$want" ]; then
    printf 'ok    %8ss  %s\n' "$seconds" "$*"
  else
    FAILED=1
    printf 'FAIL  %8ss  %s  (exit %s, expected %s; log %s)\n' "$seconds" "$*" "$rc" "$want" "$log"
    tail -n 40 "$log" | sed 's/^/      | /'
  fi
}

# serve_check: `actuator serve` on a free port answers the web app page (static
# files from the installed wheel) and /v0/version (the installed distribution's
# metadata), then exits 0 on SIGTERM. curl -f fails on any HTTP error status.
# Every route needs the server's per-start token: it is read from the start-up line that
# prints the tokenized address (`/?token=<token>`, secrets.token_urlsafe characters) and sent
# as `Authorization: Bearer <token>`, the header a program uses (server/api.py `_authorized`).
serve_check() {
  local out="$TMP/serve.out" url="" token="" pid rc=1 i=0
  "$VENV/bin/actuator" serve --port 0 --root "$TMP/jobs" >"$out" 2>&1 &
  pid=$!
  # A Ctrl-C during this step's ~1 s can leave the server running; the venv path in its
  # argv picks out only this script's: pkill -f 'actuator-clean-install.*actuator serve'.
  while { [ -z "$url" ] || [ -z "$token" ]; } && [ "$i" -lt 300 ] && kill -0 "$pid" 2>/dev/null; do
    sleep 0.1
    i=$((i + 1))
    url="$(sed -n 's|^actuator serve: \(http://[^ ]*/\).*|\1|p' "$out")"
    token="$(sed -n 's|.*/[?]token=\([A-Za-z0-9_-][A-Za-z0-9_-]*\).*|\1|p' "$out")"
  done
  [ -n "$url" ] && [ -n "$token" ] \
    && curl -fsS -H "Authorization: Bearer $token" -o /dev/null "$url" \
    && curl -fsS -H "Authorization: Bearer $token" "${url}v0/version" \
    && curl -fsS -H "Authorization: Bearer $token" "${url}v0/pipeline/blocks" -o "$TMP/pipeline-blocks.json" \
    && "$PY" -I -c 'import json, pathlib, sys
doc = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
kinds = {b["kind"] for b in doc.get("blocks") or [] if isinstance(b, dict) and "kind" in b}
stages = doc.get("stages") or []
need = {"acl_filter", "company_brain", "decision", "router", "cartridge", "soft_prompt_compose", "quantize", "eval_quantized", "bundle"}
missing = sorted(need - kinds)
assert stages and len(kinds) >= 41 and not missing, (len(stages), len(kinds), missing)
print("pipeline blocks api ok:", len(kinds), "blocks,", len(stages), "stages")' "$TMP/pipeline-blocks.json" && rc=0
  kill -TERM "$pid" 2>/dev/null || true
  wait "$pid" || rc=1
  cat "$out"
  return "$rc"
}

WHEEL=""
STUDIO_WHEEL=""
finish() {
  "$PY" -I -c '
import hashlib, json, os, platform, sys
steps_path, out, wheel, studio_wheel, python, failed = sys.argv[1:7]
steps = [json.loads(line) for line in open(steps_path)]
def info(p):
    return {"name": os.path.basename(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()} if p else None
doc = {
    "platform": platform.platform(),
    "python": python,
    "wheel": info(wheel),
    "studio_wheel": info(studio_wheel),
    "steps": steps,
    "ok": failed == "0",
}
with open(out, "w") as f:
    json.dump(doc, f, indent=2)
    f.write("\n")
' "$STEPS" "$TMP/clean-install.json" "$WHEEL" "$STUDIO_WHEEL" \
    "$("$PY" -I -c 'import sys; print(sys.version.split()[0])')" "$FAILED"
  cat "$TMP/clean-install.json"
  exit "$FAILED"
}

# Prerequisites: nothing after a failed one can run.
step "$PY" -m venv "$VENV"
[ "$FAILED" -eq 0 ] || finish
# One build path, the repository's declared backend (hatchling) through pip's
# isolated PEP 517 build -- what `pip install .` does on a machine with no
# checkout venv. Both `actuator-train` and `actuator-studio` are built here.
step "$VENV/bin/python" -m pip wheel "$REPO" --no-deps -w "$TMP/dist"
step "$VENV/bin/python" -m pip wheel "$REPO/studio" --no-deps -w "$TMP/dist"
[ "$FAILED" -eq 0 ] || finish
WHEEL="$(ls "$TMP"/dist/actuator_train-*.whl)"
STUDIO_WHEEL="$(ls "$TMP"/dist/actuator_studio-*.whl)"
# Verify the two-package license boundary before installing `[app]`.
step "$VENV/bin/python" -I -c 'import sys, zipfile
train_whl, studio_whl = sys.argv[1:3]
with zipfile.ZipFile(train_whl) as zf:
    tn = set(zf.namelist())
    tm = zf.read(next(n for n in tn if n.endswith(".dist-info/METADATA"))).decode()
with zipfile.ZipFile(studio_whl) as zf:
    sn = set(zf.namelist())
    sm = zf.read(next(n for n in sn if n.endswith(".dist-info/METADATA"))).decode()
assert "License-Expression: Apache-2.0\n" in tm, "train wheel missing Apache-2.0"
assert "License-Expression: AGPL-3.0-only\n" in sm, "studio wheel missing AGPL-3.0-only"
assert not any(n.startswith(("actuator/server/", "actuator/ui/static/", "actuator/ui/web/")) or "COPYING" in n for n in tn)
assert "actuator/ui/models.json" in tn and "actuator/server/api.py" in sn and "actuator/ui/static/index.html" in sn
assert not ({n for n in tn if ".dist-info/" not in n} & {n for n in sn if ".dist-info/" not in n})
print("split wheels verified")' "$WHEEL" "$STUDIO_WHEEL"
step "$VENV/bin/python" -m pip install "$WHEEL"
[ "$FAILED" -eq 0 ] || finish
step --exit 2 "$VENV/bin/actuator" serve
SERVE_REFUSAL_LOG="$TMP/logs/$(printf '%02d' "$N").log"
step "$VENV/bin/python" -I -c 'import pathlib, sys
text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
assert "actuator-studio" in text and "AGPL-3.0-only" in text, text
print("studio refusal verified")' "$SERVE_REFUSAL_LOG"
# Zero-PyTorch / zero-GPU core-wheel smoke checks (corpus builder, CSPD prompt composition,
# specialist/CSPD pipeline recipe validation, and pipeline block registry without torch).
step "$VENV/bin/actuator" corpus --help
step "$VENV/bin/actuator" corpus vibe "support ticket triage" --method sft --rows 20 --heldout 5 \
  --out "$TMP/vibe-spec.yaml" --json
step "$VENV/bin/actuator" corpus pull "$REPO/actuator/examples/specialist-triage.jsonl" \
  --shape decision --out "$TMP/corpus-decision" --json
step "$VENV/bin/actuator" corpus inspect "$TMP/corpus-decision" --preview 1 --json
step "$VENV/bin/actuator" compress compose-prompts --help
# Core wheel ships without huggingface_hub; scope offline mode off for catalog validation
# subprocesses only, preserving HF_HUB_OFFLINE for subsequent fixture training steps.
step env HF_HUB_OFFLINE=0 ACTUATOR_OFFLINE=0 "$VENV/bin/actuator" validate "$REPO/recipes/catalog/specialist/decision-triage-pipeline.yaml"
step env HF_HUB_OFFLINE=0 ACTUATOR_OFFLINE=0 "$VENV/bin/actuator" validate "$REPO/recipes/catalog/specialist/router-pareto-pipeline.yaml"
step env HF_HUB_OFFLINE=0 ACTUATOR_OFFLINE=0 "$VENV/bin/actuator" validate "$REPO/recipes/catalog/distill/cspd-compose-qwen3-4b.yaml"
step "$VENV/bin/python" -I -c 'import sys
from actuator.recipes.stages import EXECUTABLE_BLOCK_KINDS
assert "torch" not in sys.modules, "core pipeline block registry imported torch"
need = {"acl_filter", "company_brain", "decision", "router", "cartridge", "soft_prompt_compose", "merge_base", "qat", "circuit_breaker", "rotate", "prune_moe", "quantize", "eval_safety", "eval_quantized", "bundle"}
missing = sorted(need - set(EXECUTABLE_BLOCK_KINDS))
assert len(EXECUTABLE_BLOCK_KINDS) >= 43 and not missing, (len(EXECUTABLE_BLOCK_KINDS), missing)
print("zero-torch pipeline blocks verified:", len(EXECUTABLE_BLOCK_KINDS))'
step "$VENV/bin/python" -m pip install --find-links "$TMP/dist" "${WHEEL}[trl,search,app,docs]"
[ "$FAILED" -eq 0 ] || finish
# The journey: independent commands, each recorded.
step "$VENV/bin/actuator" --version
step "$VENV/bin/actuator" --help
step "$VENV/bin/actuator" recipes list
step "$VENV/bin/actuator" agent-docs
step "$VENV/bin/python" -c 'import pathlib, sys, tomllib, actuator; want = tomllib.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))["project"]["version"]; assert actuator.__version__ == want, (actuator.__version__, want); from actuator.control import ControlConfig; print("ok", want)' "$REPO/pyproject.toml"
step "$VENV/bin/actuator" validate smoke-sft.yaml
step "$VENV/bin/actuator" run smoke-sft.yaml --out "$TMP/run"
step "$VENV/bin/actuator" train --model "$MODEL" --data example:tiny-sft --fast --steps "$TRAIN_STEPS" \
  --export merged --out "$TMP/train"
# The consumed artifact: the SFT journey's export answers one turn
# through the README's `actuator chat`, in its one-turn form (--json: the request on
# stdin, the reply on stdout, docs/usage.md), written to chat.json for the next step.
# The fixture's reply is noise, so the check is only that a non-empty one came back.
# shellcheck disable=SC2016  # sh -c's own positional parameters, expanded by sh
step sh -c '"$0" chat "$1" --json >"$2"' "$VENV/bin/actuator" "$TMP/train/export-native" \
  "$TMP/chat.json" <<<'{"messages": [{"role": "user", "content": "Say hello."}]}'
step "$VENV/bin/python" -I -c 'import json, sys
reply = json.load(open(sys.argv[1]))["message"]["content"]
print(repr(reply))
sys.exit(not (isinstance(reply, str) and reply))' "$TMP/chat.json"
# Two more journeys: --goal preference on the repository's preference
# rows, and --goal distill on the SFT rows with the fixture as its own teacher (the
# appliance requires only that the teacher's vocabulary be the student's). The step
# after each explain reads the method the recipe compiled to, as the receipt records
# it: training.method is the recipe's transform.kind, the field the trainer is built
# from, so it does not name the trainer class that ran.
METHOD='import json, sys
method = json.load(open(sys.argv[1]))["training"]["method"]
print(method)
sys.exit(method != sys.argv[2])'
step "$VENV/bin/actuator" train --model "$MODEL" --data pref.jsonl \
  --goal preference --steps "$TRAIN_STEPS" --out "$TMP/train-preference"
step "$VENV/bin/actuator" explain "$TMP/train-preference"
step "$VENV/bin/python" -I -c "$METHOD" "$TMP/train-preference/receipt.json" dpo
step "$VENV/bin/actuator" train --model "$MODEL" --data example:tiny-sft --goal distill \
  --teacher "$MODEL" --steps "$TRAIN_STEPS" --out "$TMP/train-distill"
step "$VENV/bin/actuator" explain "$TMP/train-distill"
step "$VENV/bin/python" -I -c "$METHOD" "$TMP/train-distill/receipt.json" distill
# smoke-search.yaml on the fixture answers not_qualified
# (exit 2). A refusal at load and a failed
# search also exit 2, so the next step checks the status search.json records.
step --exit 2 "$VENV/bin/actuator" search smoke-search.yaml \
  --out "$TMP/search"
step "$VENV/bin/python" -I -c 'import json, sys
status = json.load(open(sys.argv[1]))["status"]
print(status)
sys.exit(status != "not_qualified")' "$TMP/search/search.json"
step serve_check
# The docs site from the checkout's pages (docs/site/mkdocs.yml). --strict fails the
# build on a link to a file missing from the repository and on a nav page missing from
# the repository; a page dropped only from exclude_docs is not caught (MkDocs logs it
# at INFO).
step "$VENV/bin/mkdocs" build --strict -f "$REPO/docs/site/mkdocs.yml" -d "$TMP/site"

# The uvx path: the wheel alone, in an environment uv manages. No uv on PATH is
# a failed step (exit 127), never a skip that leaves "ok" true.
step uv tool run --from "$WHEEL" actuator --help

# The installer's environment, from the same wheel: the extras it routes by hardware and the
# GGUF toolchain it places, which export finds with no --converter. The export takes the
# journey's trained model to the default q4_k_m (llama.cpp's converter, then llama-quantize);
# the seam publishes it only as a valid GGUF. Then the engine extra it adds imports: mlx_lm on
# Apple Silicon; unsloth on x86_64 Linux with an NVIDIA driver (nvidia-smi on PATH or in WSL 2's
# /usr/lib/wsl/lib, the installer's test), the one place it installs, asked for with
# --with-unsloth, in Unsloth's own environment ($INSTALLED/unsloth), which holds the same
# Actuator version as the environment beside it and leaves no Unsloth in that one; none
# otherwise. A wheel carries no uv.lock, so the versions to install are exported from the
# repository's: Actuator's side, and Unsloth's side for its environment.
INSTALLED="$TMP/env"
UNSLOTH=""
if [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] \
  && { command -v nvidia-smi >/dev/null 2>&1 || [ -x /usr/lib/wsl/lib/nvidia-smi ]; }; then
  UNSLOTH=--with-unsloth
fi
step uv export --frozen --project "$REPO" --no-hashes --no-emit-workspace \
  --all-extras --no-extra vllm-export --no-extra unsloth --quiet \
  -o "$TMP/constraints.txt"
if [ -n "$UNSLOTH" ]; then
  step uv export --frozen --project "$REPO" --no-hashes --no-emit-workspace \
    --extra unsloth --quiet -o "$TMP/unsloth-constraints.txt"
  set -- --with-unsloth --unsloth-constraints "$TMP/unsloth-constraints.txt"
else
  set --
fi
step sh "$REPO/scripts/install.sh" --source "$WHEEL" --constraints "$TMP/constraints.txt" \
  --dir "$INSTALLED" "$@"
step "$INSTALLED/bin/actuator" export "$TMP/train/export-native" --gguf --out "$TMP/gguf"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) step "$INSTALLED/bin/python" -c "import mlx_lm" ;;
esac
if [ -n "$UNSLOTH" ]; then
  step "$INSTALLED/unsloth/bin/python" -c "import unsloth"
  # The engine's own check of that environment (its Actuator version is this one's), then no
  # Unsloth left in Actuator's own.
  step "$INSTALLED/bin/python" -I -c "import sys; from actuator.adapters.trl import unsloth; why = unsloth.environment_problem(); print(why or 'ready'); sys.exit(why is not None)"
  step "$INSTALLED/bin/python" -I -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('unsloth') is not None)"
fi

finish

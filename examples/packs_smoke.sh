#!/usr/bin/env bash
# Packs smoke: the pack scaffolds and the registry.
#
#   examples/packs_smoke.sh
#
# Nothing here touches a network, a credential or a cloud provider.
#
# EXIT CODES ARE CHECKED, NOT IGNORED: a smoke test that swallowed exit codes would
# pass just as happily on a broken build.

set -uo pipefail

cd "$(dirname "$0")/.."
PY="${PY:-python}"
ACT="$PY -m actuator.cli"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

FAILURES=0
step() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }
expect() { # expect <wanted-code> <got-code> <what>
  if [ "$1" != "$2" ]; then
    printf '  !! FAIL: %s exited %s, expected %s\n' "$3" "$2" "$1"
    FAILURES=$((FAILURES + 1))
  else
    printf '  ok: %s exited %s\n' "$3" "$2"
  fi
}

# ---------------------------------------------------------------------------
step "1. actuator init probe-pack / controller-preset  (scaffolding)"
# ---------------------------------------------------------------------------
$ACT init probe-pack smoke-probes --dest "$TMP"
expect 0 $? "init probe-pack"
$ACT init controller-preset smoke-guard --dest "$TMP"
expect 0 $? "init controller-preset"
$PY - "$TMP" <<'PY'
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "smoke-probes"))
from actuator.packs.manifest import parse_manifest
from actuator.probes.pack import read_pack
import actuator_pack_smoke_probes as pack
manifest = parse_manifest(pack.MANIFEST, source="smoke:smoke-probes")
loaded = read_pack(pathlib.Path(pack.__file__).parent / "packs" / "smoke-probes")
print(f"  the scaffold's manifest validates: {manifest.name} provides {dict(manifest.provides)}")
print(f"  and its probe pack loads with its committed digest verified: "
      f"{loaded.name}, {len(loaded.prompts)} prompts")
PY
expect 0 $? "the scaffolded pack is one the registry accepts"

# ---------------------------------------------------------------------------
step "2. actuator packs list  (the registry; first-party walks the same path)"
# ---------------------------------------------------------------------------
$ACT packs list
expect 0 $? "packs list with every installed pack registered"

echo "  --- and with a manifest claiming a capability nothing can verify ---"
$PY - <<'PY'
from actuator.packs.manifest import ManifestError, parse_manifest
for summary, provides in (
    ("A pack that outperforms the baseline.", {"probes": ["x"]}),
    ("A perfectly ordinary sensor pack.", {"sensors": ["my-sensor"]}),
):
    try:
        parse_manifest({"schema": "actuator.pack/v1", "name": "bad", "version": "1",
                        "summary": summary, "provides": provides}, source="demo:bad")
        raise SystemExit("  !! FAIL: the registry accepted it")
    except ManifestError as exc:
        print("  REFUSED:", str(exc).split(". ")[0][:110])
PY
expect 0 $? "packs list refuses claims and unverifiable kinds"

# ---------------------------------------------------------------------------
if [ "$FAILURES" = "0" ]; then
  printf '\n\033[1mPacks smoke: every step behaved as specified.\033[0m\n'
else
  printf '\n\033[1mPacks smoke: %s step(s) FAILED.\033[0m\n' "$FAILURES"
fi
exit "$FAILURES"

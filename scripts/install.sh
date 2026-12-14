#!/bin/sh
# Actuator installer. Puts a pinned uv, a uv-managed Python and Actuator, with
# the torch build and the extras that fit this machine at the versions uv.lock records, and
# llama.cpp's GGUF converter and llama-quantize for `actuator export --gguf`, into one
# directory, and prints each choice with its reason. Three environments of their own are placed
# beside the GGUF toolchain only when asked: llm-compressor's (--with-llmcompressor, for
# `actuator export --vllm`), heretic's (--with-heretic, for `actuator abliterate`), and Unsloth's
# (--with-unsloth, for `actuator train --engine unsloth`; x86_64 Linux with an NVIDIA GPU, kept
# separate because Unsloth caps TRL and Transformers below the ones Actuator's own engine needs;
# the unsloth engine's training runs there, and an Unsloth an earlier release installed in
# Actuator's own environment is removed once it is made).
# Harbor (--with-harbor, for `actuator train harbor:<task set>`) and the umbrella harness extra
# (--with-harness, installing `actuator-train[harness]` for external harness adapters, guard proxy,
# and frozen-weight harness optimization) join Actuator's own environment when asked (with Docker,
# which this installer neither installs nor starts). It changes nothing outside that directory
# (no PATH or shell-profile edits) apart from uv's download cache, sends no telemetry, and uses the network only for uv's pinned release on
# GitHub, the Python build uv downloads, the package indexes (PyPI, download.pytorch.org), the
# Actuator source, and llama.cpp's pinned release and source files and heretic's pinned commit
# on GitHub. It runs on Apple Silicon Macs and on x86_64 and aarch64 Linux with glibc 2.28 or newer.
# Uninstall: delete the directory.
#
#   sh install.sh --source PATH_OR_URL [--constraints FILE] [--dir DIR]
#                 [--with-llmcompressor] [--with-heretic] [--with-unsloth]
#                 [--unsloth-constraints FILE] [--with-harbor] [--with-harness] [--dry-run]
#
# The torch build is detected from this machine; on Linux UV_TORCH_BACKEND=cu130, cu126,
# rocm7.2 (or rocm), or cpu names one instead, for an install made where its GPUs are not
# (e.g., a container image build); another cu* or rocm* value is refused before anything is
# downloaded (its PyTorch index has no build of the torch uv.lock records, or, cu132, one whose
# CUDA libraries are not the lock's), and any other value leaves the detection to choose.
# Re-running against an
# existing Actuator environment updates it in place (adding extras or upgrading Actuator)
# without deleting the environment. On a Mac no build is passed to uv, which reads
# UV_TORCH_BACKEND itself where it is set.
#
# POSIX sh rather than bash: `curl ... | sh` runs it under dash on Debian and Ubuntu. The
# work is one function called on the last line, so a truncated download runs nothing.
set -eu

# --source is required: Actuator installs from a clone of
# https://github.com/IluvatarLabs/actuator, a wheel, a wheel's URL, or a PyPI spec
# (`actuator-train` or `actuator-train==<version>`; `actuator` on PyPI is an unrelated
# project), so there is no default.
SOURCE=
# The pinned uv release (github.com/astral-sh/uv/releases). Its archive for this machine
# (uv_asset) is downloaded from the release and unpacked into $DIR/bin, uv and uvx, only once
# its SHA-256 is the one below, the .sha256 file uv publishes beside it; no installer script is
# run. The desktop app pins the same release and hashes (desktop/src-tauri/src/install.rs,
# uv_asset), and desktop/scripts/check_versions.py stops a release where the two differ.
UV_VERSION=0.13.5
# How long that archive (14 to 17 MB) may take: curl's --max-time for one try, and wget's whole
# download where `timeout` exists; the desktop app's limit too (install.rs, DOWNLOAD_LIMIT).
UV_DOWNLOAD_LIMIT=900
# Within pyproject.toml's requires-python (>=3.11); the version Actuator is tested with
# (README.md), and the one scripts/clean_install_check.sh prefers.
PYTHON=3.12
# llama.cpp's GGUF converter and prebuilt llama-quantize are put in place by the Actuator this
# installs (python -m actuator.actuators._gguf_tools, step 3), the way an export fetches them when
# they are missing: actuator/actuators/_gguf_tools.py holds the release they are pinned to and the
# hash of every file, checks each before it is used, and replaces a copy that fails, so this
# script carries no copy of either.
# The opt-in environments, each called by Actuator as a separate program. llm-compressor cannot
# share Actuator's environment: 0.15.0 requires compressed-tensors==0.20.1, where vLLM 0.33.0
# requires compressed-tensors==0.17.0. It is the release pyproject.toml's vllm-export extra
# (llmcompressor>=0.15,<0.16) and the app's add-on install: actuator compress rotate and prune
# run its SpinQuantConverter and REAPPruningModifier, which 0.14 does not have. heretic runs
# from the commit that added its headless mode (0146b27; unreleased on PyPI, whose heretic-llm
# 1.4.0 predates it), fetched as GitHub's archive of that commit, so no git is needed.
LLMCOMPRESSOR=0.15.0
HERETIC_COMMIT=0146b2760f42cf2c70d6c213b4aa5c916c5cb911
DIR=actuator-env
CONSTRAINTS=
WITH_LLMCOMPRESSOR=0
WITH_HERETIC=0
WITH_UNSLOTH=0
UNSLOTH_CONSTRAINTS=
WITH_HARBOR=0
WITH_HARNESS=0
DRY_RUN=0
# What failed, in plain words with what to do, said by `die` when a command `run` runs fails: each
# step sets it before its commands, so every failure ends on one `actuator install:` sentence, for
# the command line and the app alike, after the program's own output.
FAILED="the install stopped"
USAGE="usage: sh install.sh --source PATH_OR_URL [--constraints FILE] [--dir DIR] [--with-llmcompressor] [--with-heretic] [--with-unsloth] [--unsloth-constraints FILE] [--with-harbor] [--with-harness] [--dry-run]"

die() { echo "actuator install: $*" >&2; exit 1; }
say() { printf '  %-10s %s\n' "$1" "$2"; }
# Megabytes (10^6 bytes) as gigabytes, to the nearest tenth.
gb() { t=$(( ($1 + 50) / 100 )); echo "$((t / 10)).$((t % 10))"; }
# Prints the command so it pastes as one: arguments holding a space, bracket or @ quoted. A
# failure ends the install with FAILED's sentence.
run() {
  printf '  +'
  for a in "$@"; do
    case $a in *' '*|*\[*|*\]*|*@*) printf " '%s'" "$a" ;; *) printf ' %s' "$a" ;; esac
  done
  echo
  if [ "$DRY_RUN" -eq 0 ]; then "$@" || die "$FAILED"; fi
}
# `uv venv` on this directory's Python; on a Mac without developer tools ($STANDIN set, see
# main), with a stand-in install_name_tool that fails first on uv's PATH, for that process only.
uv_venv() {
  if [ -z "$STANDIN" ]; then
    run env UV_PYTHON_INSTALL_DIR="$DIR/python" "$DIR/bin/uv" venv --python "$PYTHON" \
      --managed-python "$@"
    return
  fi
  run mkdir -p "$STANDIN"
  if [ "$DRY_RUN" -eq 0 ]; then
    printf '#!/bin/sh\nexit 1\n' >"$STANDIN/install_name_tool" || die "$FAILED"
  fi
  run chmod +x "$STANDIN/install_name_tool"
  run env PATH="$STANDIN:$PATH" UV_PYTHON_INSTALL_DIR="$DIR/python" "$DIR/bin/uv" venv \
    --python "$PYTHON" --managed-python "$@"
  run rm -r "$STANDIN"
}
# The pinned uv archive for each machine this installer runs on, and its SHA-256.
uv_asset() {
  case $1 in
    Darwin-arm64) UV_ASSET=uv-aarch64-apple-darwin.tar.gz
      UV_SHA256=743f85035a1996ecb350659e01cd9faea9709829be09b1b4b03c73eaf3c9cd73 ;;
    Linux-x86_64) UV_ASSET=uv-x86_64-unknown-linux-gnu.tar.gz
      UV_SHA256=f68d291c75783122dad58ab77def0e13f3233f358731db5d6d7e8715603b928f ;;
    Linux-aarch64) UV_ASSET=uv-aarch64-unknown-linux-gnu.tar.gz
      UV_SHA256=4bb69cf95ed13f23713bb7bc09f241896ea0c75b7c557e615a20604b82f9c403 ;;
    *) die "no uv build is pinned for $1" ;;
  esac
}
# Whether $1 is the pinned uv: it runs and answers `uv --version` with $UV_VERSION, within 15 s
# where `timeout` exists. A uv that is missing, broken, hung or another version is fetched again.
uv_pinned() {
  [ -f "$1" ] && [ -x "$1" ] || return 1
  if command -v timeout >/dev/null 2>&1; then
    UV_SAYS=$(timeout 15 "$1" --version 2>/dev/null) || return 1
  else
    UV_SAYS=$("$1" --version 2>/dev/null) || return 1
  fi
  case $UV_SAYS in "uv $UV_VERSION"|"uv $UV_VERSION "*) return 0 ;; esac
  return 1
}
# The SHA-256 of file $1, in lowercase hex, with the tool main found ($SHA); empty if it fails.
sha256_of() {
  case $SHA in
    sha256sum) sha256sum <"$1" | awk '{ print $1 }' ;;
    shasum) shasum -a 256 <"$1" | awk '{ print $1 }' ;;
    openssl) openssl dgst -sha256 <"$1" | awk '{ print $NF }' ;;
  esac | tr 'ABCDEF' 'abcdef'
}
# Downloads the pinned uv archive into $UVTMP, bounded (curl: 3 retries, 30 s to connect, given up
# when slower than 1 KiB/s for 30 s or past $UV_DOWNLOAD_LIMIT; wget where there is no curl),
# refuses it unless its SHA-256 is $UV_SHA256, then unpacks it and moves uv and uvx into $DIR/bin,
# where uv's own installer put them with UV_UNMANAGED_INSTALL (no receipt, no PATH edits).
# $UVTMP is removed after, and by the EXIT trap when the install stops on the way.
fetch_uv() {
  UV_URL=https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$UV_ASSET
  FAILED="uv could not be downloaded from GitHub; check this computer's internet connection, then try again"
  run rm -rf "$UVTMP"
  run mkdir -p "$UVTMP/unpack"
  if [ -n "$CURL" ]; then
    run curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 30 \
      --max-time "$UV_DOWNLOAD_LIMIT" -o "$UVTMP/$UV_ASSET" "$UV_URL"
  elif command -v timeout >/dev/null 2>&1; then
    run timeout "$UV_DOWNLOAD_LIMIT" wget -q --timeout=30 --tries=3 -O "$UVTMP/$UV_ASSET" "$UV_URL"
  else
    run wget -q --timeout=30 --tries=3 -O "$UVTMP/$UV_ASSET" "$UV_URL"
  fi
  echo "  + check that the SHA-256 of $UVTMP/$UV_ASSET is $UV_SHA256 (with $SHA)"
  if [ "$DRY_RUN" -eq 0 ]; then
    GOT=$(sha256_of "$UVTMP/$UV_ASSET")
    [ "$GOT" = "$UV_SHA256" ] || die "the uv archive downloaded from $UV_URL is not the file uv $UV_VERSION published (its SHA-256 is ${GOT:-not readable with $SHA}, not $UV_SHA256), so it was not used; try again, and if this repeats, something between this computer and GitHub is changing the download"
  fi
  # $DIR/bin is made only now, and uv placed last: a directory holding bin/uv is taken for an
  # Actuator environment on the next run, and one holding anything else is refused, so a download
  # that fails or is refused leaves $DIR as it found it and the install can simply be run again.
  FAILED="uv could not be unpacked into $DIR/bin; check that its disk has room, then try again"
  run tar -xzf "$UVTMP/$UV_ASSET" --no-same-owner -C "$UVTMP/unpack"
  run mkdir -p "$DIR/bin"
  for b in uvx uv; do
    run mv -f "$UVTMP/unpack/${UV_ASSET%.tar.gz}/$b" "$DIR/bin/$b"
  done
  run rm -rf "$UVTMP"
}
# The EXIT trap, given the status the install ended with: what a step that did not finish left
# (the stand-in tool of a Mac without developer tools, uv's download) is removed, a failed
# install says how to go on, and the install still ends with that status.
on_exit() {
  [ -z "$STANDIN" ] || rm -rf "$STANDIN"
  rm -rf "$UVTMP"
  [ "$1" -eq 0 ] || echo "$EXIT_NOTE" >&2
  exit "$1"
}

main() {
  while [ $# -gt 0 ]; do
    case $1 in
      --dir) DIR=${2:?--dir needs a directory}; shift 2 ;;
      --source) SOURCE=${2:?--source needs a wheel, a checkout or a URL}; shift 2 ;;
      --constraints) CONSTRAINTS=${2:?--constraints needs a file}; shift 2 ;;
      --with-llmcompressor) WITH_LLMCOMPRESSOR=1; shift ;;
      --with-heretic) WITH_HERETIC=1; shift ;;
      --with-unsloth) WITH_UNSLOTH=1; shift ;;
      --unsloth-constraints) UNSLOTH_CONSTRAINTS=${2:?--unsloth-constraints needs a file}; shift 2 ;;
      --with-harbor) WITH_HARBOR=1; shift ;;
      --with-harness) WITH_HARNESS=1; shift ;;
      --dry-run) DRY_RUN=1; shift ;;
      -h|--help) echo "$USAGE"; exit 0 ;;
      *) echo "$USAGE" >&2; exit 2 ;;
    esac
  done
  [ -n "$SOURCE" ] || die "give --source: the path of a clone of https://github.com/IluvatarLabs/actuator (. from inside it), a wheel, a wheel's URL, or a PyPI spec (actuator-train)"
  case $DIR in /*) ;; *) DIR=$PWD/${DIR#./} ;; esac
  UPDATING=0
  if [ -e "$DIR" ] && [ -n "$(ls -A "$DIR")" ]; then
    if [ -f "$DIR/pyvenv.cfg" ] || [ -x "$DIR/bin/python" ] || [ -x "$DIR/bin/uv" ]; then
      UPDATING=1
      say mode "updating existing Actuator environment in $DIR in place (no reinstall required)"
    else
      die "$DIR exists, is not empty, and is not an Actuator environment; choose another --dir"
    fi
  fi
  SRC_MODE=url
  case $SOURCE in
    *://*)
      KIND="a URL given with --source"
      SRC_MODE=url ;;
    actuator-train|actuator-train'='*|actuator-train'<'*|actuator-train'>'*|actuator-train'~'*|actuator-train'!'*)
      KIND="a PyPI package spec given with --source"
      SRC_MODE=pypi ;;
    *)
      [ -e "$SOURCE" ] || die "source not found: $SOURCE"
      if [ -d "$SOURCE" ]; then
        SOURCE=$(cd "$SOURCE" && pwd)
        if [ -f "$SOURCE/studio/pyproject.toml" ]; then SRC_MODE=checkout_split
        else SRC_MODE=checkout; fi
      else
        SOURCE=$(cd "$(dirname "$SOURCE")" && pwd)/$(basename "$SOURCE")
        SRC_MODE=wheel
      fi
      KIND="a local path given with --source" ;;
  esac
  # The versions to install are the ones uv.lock records, never a fresh resolution per machine
  # (that can put datasets 4.8.5 on one platform and 5.0.1 on another). uv installs
  # a locked project through `uv sync`, which needs the project's source tree and has no
  # --torch-backend ("At present, --torch-backend is only available in the uv pip interface",
  # uv 0.13.5 docs/guides/integration/pytorch.md); so the lock is exported, uv's documented
  # route to other installs (docs/concepts/projects/export.md), and given to `uv pip install` as
  # constraints, which pin every package it installs and install nothing on their own
  # (docs/pip/compile.md, "Adding constraints"). A checkout carries its uv.lock; a wheel, URL,
  # or PyPI spec carries none, so it is given a file exported from the uv.lock of the checkout
  # it was built from.
  if [ -n "$CONSTRAINTS" ]; then
    [ -f "$CONSTRAINTS" ] || die "constraints file not found: $CONSTRAINTS"
    CONSTRAINTS=$(cd "$(dirname "$CONSTRAINTS")" && pwd)/$(basename "$CONSTRAINTS")
    LOCK="the versions $CONSTRAINTS records (given with --constraints)"
  elif [ -d "$SOURCE" ] && [ -f "$SOURCE/uv.lock" ]; then
    LOCK="the versions $SOURCE/uv.lock records"
  else
    die "$SOURCE carries no uv.lock, so give the versions to install with --constraints FILE, a file exported from the uv.lock of the checkout it was built from (uv export --frozen --no-hashes --no-emit-workspace --all-extras --no-extra vllm-export --no-extra unsloth -o FILE)"
  fi

  # The backend, detected before any Python exists. uv.lock records torch 2.14: the constraints
  # exported from it below hold 2.14.0 on Linux (the lock's vLLM pins it) and 2.14.1 on macOS.
  # Its stable builds: CUDA 12.6, 13.0 and 13.2, and ROCm
  # 7.2 and 7.14 (pytorch RELEASE.md on main, Release Compatibility Matrix; v2.14.0
  # .github/scripts/generate_binary_build_matrix.py:46), macosx_14_0_arm64 on PyPI, and CPU;
  # Linux wheels are manylinux_2_28. This installer takes CUDA 12.6 and 13.0 (13.0 is PyPI's
  # build, whose CUDA libraries the lock records), ROCm 7.2 (the newest ROCm the pinned uv
  # names, uv 0.13.5 crates/uv-torch/src/backend.rs) and CPU: download.pytorch.org's cu128 index
  # stops at torch 2.11.0, cu129 at 2.13.0, rocm6.3 and rocm6.4 at 2.9.1, rocm7.0 at 2.10.0 and
  # rocm7.1 at 2.13.0. The GPUs each CUDA build carries kernels for, SASS only (pytorch v2.14.0
  # .ci/manywheel/build_env_setup.py:72-89, as in 2.13):
  #   x86_64:  cu130 sm_75-sm_120   cu126 sm_50-sm_90
  #   aarch64: cu130 sm_80-sm_120   cu126 sm_80, sm_90
  # The ROCm 7.2 build is x86_64 only, carries ROCm 7.2.1's own libraries, and has kernels for
  # gfx900, gfx906, gfx908, gfx90a, gfx942, gfx950, gfx1030, gfx1100-gfx1103, gfx1150, gfx1151,
  # gfx1200 and gfx1201 (v2.14.0 .ci/docker/manywheel/build.sh:81-110); the machine needs an
  # amdgpu kernel driver ROCm 7.2.1 supports: 6.4.x, or 30.10 to 30.30 (AMD's ROCm 7.2.1
  # compatibility matrix, "AMD GPU Driver"; driver and user space are kept compatible up to a
  # year apart).
  # A CUDA 12 driver runs any 12.x build (NVIDIA's minor-version compatibility); 13.0 needs
  # R580+. Once an NVIDIA driver is found there is no CPU fallback: a CPU build on a GPU
  # machine would install cleanly and train far slower without saying why.
  # A route can be named instead of detected, with uv's own variable for the torch build,
  # UV_TORCH_BACKEND (`uv pip install --torch-backend`; its `auto` means detect, as here): for an
  # install made where its GPUs are not, such as a container image built without them.
  # Nothing is asked of a driver then, so the GPUs that run it must be ones that build covers.
  # Only a value that is one of this installer's Linux routes (cu130, cu126, rocm7.2 or rocm, or
  # cpu) names one; another cu* or rocm* value is refused here, before anything is downloaded.
  # On Linux any other value leaves the detection to choose, and the detected build is passed to
  # uv as --torch-backend, which uv takes over its variable.
  # On a Mac the installer passes uv no --torch-backend (the build is PyPI's default), so uv reads
  # UV_TORCH_BACKEND itself where it is set.
  # On every platform, beside the extras each branch below adds: the trainer, lm-eval, which
  # `--eval lm-eval:<task>` needs (pyproject.toml [eval]), and Optuna, which `actuator search` needs
  # ([search]), so the flags the README shows work with no further step.
  OS=$(uname -s) ARCH=$(uname -m) TAG="" EXTRAS=trl,eval,search,app
  EXTRAS_WHY="the trainer (TRL, transformers, torch), lm-eval (for --eval lm-eval:<task>), Optuna (for actuator search), and Actuator Studio (actuator-studio, AGPL-3.0-only: FastAPI, Uvicorn, Web UI for actuator ui)"
  # The machines this installer has a checked uv and llama.cpp build for (uv_asset;
  # actuator/actuators/_gguf_tools.py), told before anything is downloaded. On Linux the C library
  # too: every route installs torch, whose Linux wheels on PyPI and on every PyTorch index
  # (download.pytorch.org/whl/<build>/torch) are manylinux_2_28 only, as are torchvision's and
  # vLLM's (uv.lock), so they need glibc 2.28 or newer and none runs on musl. Each probe is
  # guarded, so a missing getconf or ldd cannot end the script under set -e; a C library neither
  # names is said and left to uv, which refuses wheels this machine cannot run.
  case $OS in
    Darwin|Linux) ;;
    *) die "this installer runs on Linux and on Apple Silicon Macs, and this computer reports $OS $ARCH; on Windows, run it in WSL 2" ;;
  esac
  if [ "$OS" = Linux ]; then
    case $ARCH in
      x86_64|aarch64) ;;
      *) die "this installer runs on x86_64 and aarch64 Linux and on Apple Silicon Macs (the computers it has a checked uv and llama.cpp build for), and this computer is Linux $ARCH" ;;
    esac
    GLIBC=$(getconf GNU_LIBC_VERSION 2>/dev/null || true)
    case $GLIBC in
      'glibc '*) GLIBC=${GLIBC#glibc } ;;
      *) LDD=$(ldd --version 2>&1 || true)
         case $LDD in
           *musl*) die "this Linux uses the musl C library (Alpine, for one), and torch publishes no Linux wheels for musl; install on a Linux that uses glibc (Debian, Ubuntu, Fedora, or a container of one)" ;;
         esac
         GLIBC=$(printf '%s\n' "$LDD" | awk 'NR == 1 { print $NF }') ;;
    esac
    case $GLIBC in
      [0-9]*.[0-9]*)
        G_MAJOR=${GLIBC%%.*} G_MINOR=${GLIBC#*.}
        G_MINOR=${G_MINOR%%[!0-9]*} ;;
      *) G_MAJOR='' G_MINOR='' ;;
    esac
    case $G_MAJOR.$G_MINOR in
      *[!0-9.]*|.*|*.) say libc "not identified (neither getconf GNU_LIBC_VERSION nor ldd --version named a glibc version); torch's Linux wheels need glibc 2.28 or newer, and uv refuses them where it is older" ;;
      *) if [ "$G_MAJOR" -lt 2 ] || { [ "$G_MAJOR" -eq 2 ] && [ "$G_MINOR" -lt 28 ]; }; then
           die "this Linux has glibc $GLIBC, and torch's Linux wheels need glibc 2.28 or newer (manylinux_2_28); install on a newer Linux (Ubuntu 20.04, Debian 10, RHEL 8 and later have it)"
         fi ;;
    esac
  fi
  NVSMI=$(command -v nvidia-smi || true)
  if [ -z "$NVSMI" ] && [ -x /usr/lib/wsl/lib/nvidia-smi ]; then NVSMI=/usr/lib/wsl/lib/nvidia-smi; fi
  NAMED=auto
  case $OS:${UV_TORCH_BACKEND:-} in
    Linux:cu130|Linux:cu126|Linux:cpu) NAMED=$UV_TORCH_BACKEND ;;
    Linux:rocm|Linux:rocm7.2) NAMED=rocm7.2 ;;
    Linux:cu*|Linux:rocm*) die "UV_TORCH_BACKEND=$UV_TORCH_BACKEND is not a build this installer sets up for the torch uv.lock records: name cu130 or cu126 (NVIDIA), rocm7.2 (AMD, x86_64) or cpu, or unset it to let the installer choose" ;;
  esac
  MIN130=75 MIN126=50
  if [ "$ARCH" = aarch64 ]; then MIN130=80 MIN126=80; fi
  ROCM_ONLY="PyTorch builds ROCm for x86_64 only, and this machine is Linux $ARCH; set UV_TORCH_BACKEND=cpu for the CPU-only build"
  ROCM_NEEDS="PyTorch's ROCm 7.2 build: it carries ROCm 7.2's own libraries, and its GPUs need to be ones it is built for (gfx900, gfx906, gfx908, gfx90a, gfx942, gfx950, gfx1030, gfx1100 to gfx1103, gfx1150, gfx1151, gfx1200, gfx1201), with an amdgpu kernel driver ROCm 7.2 supports (AMD's compatibility matrix: 6.4.x, or 30.10 to 30.30)"
  if [ "$NAMED" != auto ]; then
    case $NAMED in
      cpu) TAG=cpu
         say backend "cpu: as UV_TORCH_BACKEND names it"
         say torch "cpu, https://download.pytorch.org/whl/cpu: the CPU-only build" ;;
      rocm7.2) TAG=$NAMED
         [ "$ARCH" = x86_64 ] || die "$ROCM_ONLY"
         say backend "rocm: $TAG on $ARCH, as UV_TORCH_BACKEND names it; no AMD driver is asked here"
         say torch "$TAG, https://download.pytorch.org/whl/$TAG: $ROCM_NEEDS" ;;
      *) TAG=$NAMED
         WHY="torch's CUDA build UV_TORCH_BACKEND names; no NVIDIA driver is asked here, so the GPUs that run it need what this build needs (cu130: a CUDA 13 driver and sm_$MIN130-sm_120 GPUs; cu126: a CUDA 12 driver and sm_$MIN126-sm_90 GPUs)"
         say backend "cuda: $NAMED on $ARCH, as UV_TORCH_BACKEND names it" ;;
    esac
  elif [ "$OS" = Darwin ]; then
    [ "$ARCH" = arm64 ] || die "torch's only macOS wheel is for Apple Silicon (macosx_14_0_arm64); this shell reports $ARCH (an Intel Mac, or a Rosetta shell)"
    MACOS=$(sw_vers -productVersion)
    [ "${MACOS%%.*}" -ge 14 ] || die "torch's only macOS wheel needs macOS 14 or newer (macosx_14_0_arm64); this Mac runs $MACOS"
    say backend "mps: Apple Silicon, macOS $MACOS"
    say torch "PyPI, the default index: the PyTorch matrix's macOS package, which carries MPS"
    EXTRAS=$EXTRAS,mlx EXTRAS_WHY="$EXTRAS_WHY, and mlx-lm (the Mac engine: LoRA training on Apple's GPU)"
  elif [ "$OS" = Linux ] && [ -n "$NVSMI" ]; then
    SMI=$("$NVSMI") || die "the NVIDIA driver did not answer; repair or reinstall the NVIDIA driver, then try again"
    CUDA=$(printf '%s\n' "$SMI" | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)
    [ -n "$CUDA" ] || die "the NVIDIA driver reports no CUDA version; update the NVIDIA driver, then try again"
    CAPS=$("$NVSMI" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .' | sort -n)
    LO=$(echo "$CAPS" | head -n 1) HI=$(echo "$CAPS" | tail -n 1) MAJOR=${CUDA%%.*}
    case "$LO$HI" in
      ''|*[!0-9]*) die "the NVIDIA driver did not say which kind of GPUs these are; update the NVIDIA driver, then try again" ;;
    esac
    say backend "cuda: the NVIDIA driver supports CUDA $CUDA; GPUs sm_$LO..sm_$HI on $ARCH"
    if [ "$MAJOR" -ge 13 ] && [ "$LO" -ge "$MIN130" ]; then
      TAG=cu130; WHY="torch's CUDA 13.0 build: the driver supports 13.0 and it has kernels for these GPUs"
    elif [ "$MAJOR" -ge 12 ] && [ "$LO" -ge "$MIN126" ] && [ "$HI" -lt 100 ]; then
      TAG=cu126; WHY="torch's CUDA 12.6 build: it has kernels for these GPUs and runs on this driver"
    else
      die "no CUDA build of the torch this installs fits (on $ARCH, cu130 needs a CUDA 13 driver and sm_$MIN130-sm_120 GPUs; cu126 a CUDA 12 driver and sm_$MIN126-sm_90 GPUs); update the NVIDIA driver, then try again"
    fi
  else
    VENDORS=
    if [ "$OS" = Linux ]; then
      for dev in /sys/bus/pci/devices/*; do
        [ -r "$dev/class" ] && [ -r "$dev/vendor" ] || continue
        case $(cat "$dev/class") in 0x03*) VENDORS="$VENDORS $(cat "$dev/vendor")" ;; esac
      done
    fi
    case $VENDORS in
      *0x10de*) die "this machine has an NVIDIA GPU but no NVIDIA driver answers; install the NVIDIA driver, then try again" ;;
    esac
    # An AMD GPU with ROCm (its kernel driver's /dev/kfd, rocm-smi, or /opt/rocm) takes PyTorch's
    # ROCm 7.2 build, whatever ROCm is installed: the build carries its own ROCm libraries, and
    # 7.2 is the one ROCm build of the locked torch the pinned uv names (above).
    ROCM_VER=
    if [ "$OS" = Linux ] && { [ -e /dev/kfd ] || command -v rocm-smi >/dev/null 2>&1 || [ -r /opt/rocm/.info/version ]; }; then
      if [ -r /opt/rocm/.info/version ]; then
        ROCM_VER=$(cut -d- -f1 /opt/rocm/.info/version | cut -d. -f1-2)
      fi
      [ "$ARCH" = x86_64 ] || die "$ROCM_ONLY"
      TAG=rocm7.2
      say backend "rocm: AMD ROCm found (/dev/kfd, rocm-smi or /opt/rocm${ROCM_VER:+, ROCm $ROCM_VER installed})"
      say torch "$TAG, https://download.pytorch.org/whl/$TAG: $ROCM_NEEDS"
    else
      TAG=cpu
      case $VENDORS in
        *0x1002*) say backend "cpu: AMD GPU (PCI vendor 0x1002) detected without ROCm (/dev/kfd or rocm-smi not found); install ROCm or set UV_TORCH_BACKEND=rocm7.2 for GPU acceleration" ;;
        *) say backend "cpu: $OS $ARCH with no NVIDIA or AMD ROCm GPU detected" ;;
      esac
      say torch "cpu, https://download.pytorch.org/whl/cpu: the CPU-only build"
    fi
  fi
  # The CUDA route, detected or named.
  case $TAG in cu*)
    if [ -z "${CC+set}" ] && ! command -v gcc >/dev/null 2>&1 && ! command -v clang >/dev/null 2>&1; then
      NOCC="this computer has no C compiler (gcc or clang), which running a model on an NVIDIA GPU needs to build the launchers of its kernels; install one with sudo apt install gcc (Debian, Ubuntu) or sudo dnf install gcc (Fedora), then run this again"
      [ "$DRY_RUN" -eq 1 ] || die "$NOCC"
      say compiler "$NOCC"
    fi
    say torch "$TAG, https://download.pytorch.org/whl/$TAG: $WHY"
    EXTRAS=$EXTRAS,cuda
    EXTRAS_WHY="$EXTRAS_WHY, the CUDA levers (Liger, the Hub's FlashAttention kernel, bitsandbytes, flash-linear-attention for hybrid models' linear-attention layers, torchao on x86_64)"
    if [ "$ARCH" != x86_64 ]; then
      say torchao "left out: PyTorch's $TAG index publishes torchao for x86_64 only, so export --torchao and quantization-aware training need an x86_64 machine"
    fi
    # vLLM on the cu130 route only. No vLLM installs beside torch 2.14.0+cu126 (as the pinned uv
    # resolves it): the builds on vLLM's CUDA 12 index (wheels.vllm.ai/cu126) require
    # torch 2.10 or 2.11, and the lock's vLLM 0.33.0 requires torchcodec 1.0.0, which PyTorch's
    # cu126 index does not have, so with vLLM in the set this route did not install at all.
    # Without it GRPO generates with transformers: the recipe leaves training.use_vllm out where
    # vLLM is not installed and says so (recipes/train.py).
    if [ "$TAG" = cu130 ]; then
      EXTRAS=$EXTRAS,vllm EXTRAS_WHY="$EXTRAS_WHY; vLLM for GRPO generation (CUDA 13.0 wheel)"
    else
      say vllm "left out: no vLLM release installs beside the $TAG build of the torch uv.lock records, so GRPO generates its answers with transformers here; with a CUDA 13 driver (R580 or newer) this installer picks the cu130 build, which has vLLM"
    fi ;;
  esac
  # Unsloth's engine only when asked, installed into an environment of its own ($DIR/unsloth),
  # because Unsloth caps TRL and Transformers below what Actuator's [trl]/[cuda] need (unsloth
  # 2026.12: trl<=1.15.0, transformers<=5.17.0). Actuator's [unsloth] extra brings what the
  # training stage imports there; the installer adds harbor there too when it adds it to
  # Actuator's own (--with-harbor: the training plays the task sets). No vLLM: the TRL Unsloth
  # takes supports vLLM up to 0.30.0, below what this torch runs. It trains on NVIDIA
  # GPUs and installs on x86_64 Linux alone: unsloth_zoo needs torchao, which PyTorch's CUDA
  # indexes publish for x86_64 only (pyproject.toml, [unsloth]). Asked for anywhere else, it
  # stops here, before any download.
  if [ "$WITH_UNSLOTH" -eq 1 ]; then
    case "$OS-$ARCH-$TAG" in
      Linux-x86_64-cu*) ;;
      *) die "--with-unsloth: Unsloth's engine trains on NVIDIA GPUs and installs on x86_64 Linux only (its unsloth_zoo needs torchao, which PyTorch's CUDA indexes publish for x86_64 alone), and this machine is $OS $ARCH${TAG:+ with the $TAG backend}; run again without --with-unsloth" ;;
    esac
  fi
  if [ -n "$UNSLOTH_CONSTRAINTS" ]; then
    [ "$WITH_UNSLOTH" -eq 1 ] || die "--unsloth-constraints gives the versions of Unsloth's environment, which only --with-unsloth makes; add --with-unsloth or drop it"
    [ -f "$UNSLOTH_CONSTRAINTS" ] || die "constraints file not found: $UNSLOTH_CONSTRAINTS"
    UNSLOTH_CONSTRAINTS=$(cd "$(dirname "$UNSLOTH_CONSTRAINTS")" && pwd)/$(basename "$UNSLOTH_CONSTRAINTS")
  fi
  if [ "$WITH_HARBOR" -eq 1 ] && [ "$WITH_HARNESS" -eq 0 ]; then
    case "$OS" in
      Linux|Darwin)
        EXTRAS=$EXTRAS,harbor
        if [ "$OS" = Darwin ]; then
          EXTRAS_WHY="$EXTRAS_WHY; Harbor & OpenEnv, asked for with --with-harbor (macOS supports frozen-weight harness refinement and validation; online GPU RL requires Linux CUDA)"
          say harbor "macOS install: frozen-weight harness refinement and validation are supported here; online GPU RL requires Linux with CUDA"
        else
          EXTRAS_WHY="$EXTRAS_WHY; Harbor & OpenEnv, asked for with --with-harbor (actuator train harbor:<task set> runs each task in its container through it)"
        fi ;;
      *) die "--with-harbor: container task sets are supported on Linux and macOS, and this machine is $OS $ARCH; run again without --with-harbor" ;;
    esac
    command -v docker >/dev/null 2>&1 || say docker "not on PATH: a task set's tasks run in Docker containers, which this installer neither installs nor starts; install Docker (docs.docker.com/engine/install) before running container tasks"
  fi
  if [ "$WITH_HARNESS" -eq 1 ]; then
    case "$OS" in
      Linux|Darwin)
        EXTRAS=$EXTRAS,harness
        if [ "$OS" = Darwin ]; then
          EXTRAS_WHY="$EXTRAS_WHY; Harness adapters, Harbor, guard proxy, and GEPA/SkillOpt optimizers, asked for with --with-harness (actuator-train[harness]; macOS supports frozen-weight harness refinement and validation; online GPU RL requires Linux CUDA)"
          say harness "macOS install: frozen-weight harness refinement and validation are supported here; online GPU RL requires Linux with CUDA"
        else
          EXTRAS_WHY="$EXTRAS_WHY; Harness adapters, Harbor, guard proxy, and GEPA/SkillOpt optimizers, asked for with --with-harness (actuator-train[harness])"
        fi ;;
      *) die "--with-harness: harness adapters are supported on Linux and macOS, and this machine is $OS $ARCH; run again without --with-harness" ;;
    esac
    command -v docker >/dev/null 2>&1 || say docker "not on PATH: harness task containers run under Docker, which this installer neither installs nor starts; install Docker (docs.docker.com/engine/install) before running container tasks"
  fi
  say extras "$EXTRAS: $EXTRAS_WHY"
  GGUF=$DIR/llama.cpp
  say gguf "$GGUF, for actuator export --gguf: llama.cpp's converter, run by Actuator's own Python, and its prebuilt llama-quantize, at the release Actuator pins, every file checked against Actuator's list (Actuator fetches them on Linux and Apple Silicon Macs; it does not fetch the export tools on Windows yet, so there the file is made in WSL)"
  if [ "$WITH_LLMCOMPRESSOR" -eq 1 ]; then
    say compressor "llm-compressor $LLMCOMPRESSOR in $DIR/llm-compressor, an environment of its own (its pins cannot share Actuator's), for actuator export --vllm"
  fi
  if [ "$WITH_HERETIC" -eq 1 ]; then
    say heretic "heretic at commit $HERETIC_COMMIT (its headless mode) in $DIR/heretic, an environment of its own, for actuator abliterate"
  fi
  if [ "$WITH_UNSLOTH" -eq 1 ]; then
    US_EXTRAS=unsloth
    case ",$EXTRAS," in *,harbor,*) US_EXTRAS=$US_EXTRAS,harbor ;; esac
    if [ -n "$UNSLOTH_CONSTRAINTS" ]; then
      US_LOCK="the versions $UNSLOTH_CONSTRAINTS records (given with --unsloth-constraints)"
    elif [ -d "$SOURCE" ] && [ -f "$SOURCE/uv.lock" ]; then
      US_LOCK="the versions $SOURCE/uv.lock records for it"
    else
      US_LOCK="the newest releases Unsloth's own requirements take (no --unsloth-constraints given, and $SOURCE carries no uv.lock)"
    fi
    say unsloth "Actuator's $US_EXTRAS extras in $DIR/unsloth, an environment of its own (Unsloth caps TRL and Transformers below Actuator's own engine's), where actuator train --engine unsloth trains, at $US_LOCK, with the torch build Actuator's own runs (kept in $DIR/unsloth/constraints.txt where recorded)"
  fi
  say lock "$LOCK, so every machine installs the same ones (kept in $DIR/constraints.txt)"
  # Where the torch-backend routing overrides the lock. uv.lock records PyPI's torch 2.14, which
  # is the CUDA 13.0 build: its CUDA requirements are the cu130 index's, word for word
  # (cuda-toolkit 13.0.3, cuda-bindings >=13.0.3, nvidia-*-cu13). The cu126 build pins
  # cuda-toolkit 12.6.3 and cuda-bindings <13 instead, which the lock's pins would refuse, so on
  # cu126 the CUDA runtime's own packages follow torch's build. The rocm7.2 build requires
  # triton-rocm, which its index serves, in triton's place, so on rocm the CUDA-only lines go.
  # Every other version is the lock's: `==2.14.0` admits 2.14.0+cu130, +cu126, +cpu and +rocm7.2
  # (PEP 440 ignores a local label the specifier omits), and the indexes hold the locked
  # torchvision, torchao and torchaudio wherever a route installs them (each route resolved with
  # the pinned uv).
  case $TAG in
    cu12*) say lock "except the CUDA 13 runtime packages (cuda-*, nvidia-*): torch's $TAG build brings its own CUDA 12 ones" ;;
    rocm*) say lock "except CUDA-only packages (cuda-*, nvidia-*, triton): torch's $TAG build brings ROCm's own libraries and triton-rocm" ;;
  esac
  # uv runs `install_name_tool -id` on each Python it downloads and only warns if that fails (uv
  # 0.13.5 crates/uv-python-discovery/src/installation.rs,
  # crates/uv-python-managed/src/macos_dylib.rs:8-32). On a Mac without the Command Line Tools,
  # /usr/bin/install_name_tool is Apple's stub, which opens the "install developer tools" dialog
  # instead (uv #14893, open). So when no developer directory holding the real tool is selected
  # (found by path: xcode-select -p only prints it; running the tool would open the dialog), uv
  # venv runs with a stand-in that fails, first on its PATH. The patch matters only for building
  # native extensions against this Python, which needs those tools anyway. Unsloth's installer
  # takes the same route; this is written for this script.
  STANDIN=
  if [ "$OS" = Darwin ]; then
    DEVDIR=$(xcode-select -p 2>/dev/null || true)
    if [ -z "$DEVDIR" ] || { [ ! -x "$DEVDIR/usr/bin/install_name_tool" ] &&
      [ ! -x "$DEVDIR/Toolchains/XcodeDefault.xctoolchain/usr/bin/install_name_tool" ]; }; then
      STANDIN=$DIR/no-devtools
    fi
  fi
  if [ -n "$STANDIN" ]; then
    say python "$PYTHON, uv-managed, in $DIR/python: inside requires-python >=3.11; the version Actuator is tested with. This Mac has no developer tools, so uv's install-name step gets a stand-in that fails (uv warns about it) and Apple's dialog never opens"
  else
    say python "$PYTHON, uv-managed, in $DIR/python: inside requires-python >=3.11; the version Actuator is tested with"
  fi
  # uv: the pinned one already in $DIR/bin is kept; otherwise it is downloaded, which needs curl
  # (else wget), tar and a SHA-256 tool (sha256sum, else shasum, stock on macOS, else openssl),
  # each found here, before anything is made or fetched: a download that cannot be checked is
  # never made.
  uv_asset "$OS-$ARCH"
  UVTMP=$DIR/uv-download CURL='' SHA='' UV_KEEP=0
  if uv_pinned "$DIR/bin/uv"; then UV_KEEP=1; fi
  if [ "$UV_KEEP" -eq 1 ]; then
    say uv "$UV_VERSION, pinned, the one already in $DIR/bin (it answers uv --version with $UV_VERSION)"
  else
    CURL=$(command -v curl || true)
    [ -n "$CURL" ] || command -v wget >/dev/null 2>&1 ||
      die "curl or wget is needed to download uv; install curl (sudo apt install curl on Debian and Ubuntu, sudo dnf install curl on Fedora), then try again"
    command -v tar >/dev/null 2>&1 || die "tar is needed to unpack uv; install tar, then try again"
    for t in sha256sum shasum openssl; do
      if command -v "$t" >/dev/null 2>&1; then SHA=$t; break; fi
    done
    [ -n "$SHA" ] || die "no SHA-256 tool (sha256sum, shasum or openssl) was found, so uv's download could not be checked and is not made; install coreutils (it has sha256sum), then try again"
    say uv "$UV_VERSION, pinned, in $DIR/bin, from https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$UV_ASSET, used only if its SHA-256 is the one uv published (checked with $SHA)"
  fi
  say source "$SOURCE ($KIND)"
  say directory "$DIR, with pip in $DIR/bin, for adding extras later"

  # What this route downloads, in MB, before anything does: the wheels each route resolves to
  # with the pinned uv for Python 3.12 (uv pip compile with these constraints, extras and
  # --torch-backend), summed from PyPI's and download.pytorch.org's file sizes, plus
  # about 100 MB of uv, Python and llama.cpp. cu130: 4,530 MB of wheels on aarch64, 4,486 on
  # x86_64 (torch 555, its CUDA 13 libraries 2,557, vLLM 336). cu126: 3,921 on x86_64 (torch
  # 869, its CUDA 12 libraries 2,528), 3,333 on aarch64. CPU: 415 on x86_64 (torch 196), 369 on
  # aarch64. rocm7.2: 6,807 (torch 6,225, triton-rocm 362). macOS: 387 (torch 127, and mlx-metal
  # at 80, its largest wheel, for macOS 26). Harbor adds 58 MB (the lock). Unsloth's
  # environment takes the torch build Actuator's own runs, and the libraries both share, from
  # uv's cache, and adds about 120 MB: Unsloth and unsloth_zoo (40) and its own TRL,
  # Transformers, SciPy, NumPy and diffusers (the lock's cp312 x86_64 wheels). llm-compressor's
  # and heretic's environments take torch from uv's cache and resolve their own few packages
  # afresh, about 100 MB each at most.
  case $TAG in
    cu130) DOWNLOAD=4640 ;;
    cu12*) DOWNLOAD=4030 ;;
    rocm*) DOWNLOAD=6910 ;;
    cpu) DOWNLOAD=520 ;;
    '') DOWNLOAD=490 ;;
  esac
  [ "$WITH_UNSLOTH" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 120))
  if [ "$WITH_HARNESS" -eq 1 ]; then
    DOWNLOAD=$((DOWNLOAD + 90))
  elif [ "$WITH_HARBOR" -eq 1 ]; then
    DOWNLOAD=$((DOWNLOAD + 60))
  fi
  [ "$WITH_LLMCOMPRESSOR" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 100))
  [ "$WITH_HERETIC" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 100))
  if [ "$UPDATING" -eq 1 ]; then
    # Incremental update reuses installed torch/CUDA wheels; only check space for new extras.
    DOWNLOAD=250
    [ "$WITH_UNSLOTH" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 120))
    if [ "$WITH_HARNESS" -eq 1 ]; then
      DOWNLOAD=$((DOWNLOAD + 90))
    elif [ "$WITH_HARBOR" -eq 1 ]; then
      DOWNLOAD=$((DOWNLOAD + 60))
    fi
    [ "$WITH_LLMCOMPRESSOR" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 150))
    [ "$WITH_HERETIC" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 150))
  fi
  # At most that much: a second install (an update) reuses what uv's cache already holds.
  say download "up to about $(gb "$DOWNLOAD") GB"
  # On disk it takes about twice that: uv's cache holds the packages unpacked (5.1 GB after a
  # [trl,cuda] CUDA install, whose download the lock puts at 2.96 GB), and the environment
  # hard-links into that cache where the two share a filesystem and copies it where they do
  # not, so the filesystem of --dir holds about that much either way. The rocm7.2 route takes
  # more: a real install held 16 GB there, from 6.8 GB of wheels, so three times its
  # download. Checked there with POSIX df: the first existing directory on the way to --dir, and
  # its Available column, the one before the Capacity percentage (a name or a mount point may
  # hold spaces).
  NEED=$((DOWNLOAD * 2))
  case $TAG in rocm*) [ "$UPDATING" -eq 1 ] || NEED=$((DOWNLOAD * 3)) ;; esac
  WHERE=$DIR
  while [ ! -e "$WHERE" ]; do WHERE=$(dirname "$WHERE"); done
  FREE=$(df -Pk "$WHERE" 2>/dev/null |
    awk 'NR == 2 { for (i = 2; i <= NF; i++) if ($i ~ /%$/) { print $(i - 1); exit } }')
  case $FREE in
    ''|*[!0-9]*) say disk "free space not checked: df -Pk reported none for $WHERE" ;;
    *) FREE=$((FREE * 1024 / 1000000))
       [ "$FREE" -ge "$NEED" ] || die "this install downloads up to about $(gb "$DOWNLOAD") GB and takes about $(gb "$NEED") GB on disk, and the disk it installs on has $(gb "$FREE") GB free; free some space on that disk, then try again" ;;
  esac
  # The phases, one line each: the tools beside Actuator are a phase only where there are some.
  EXTRA="llama.cpp's GGUF converter and llama-quantize"
  [ "$WITH_LLMCOMPRESSOR" -eq 0 ] || EXTRA="$EXTRA, llm-compressor"
  [ "$WITH_HERETIC" -eq 0 ] || EXTRA="$EXTRA, heretic"
  [ "$WITH_UNSLOTH" -eq 0 ] || EXTRA="$EXTRA, unsloth"
  STEPS=4

  say step "1/$STEPS: the installer and Python"
  FAILED="$DIR could not be created; check that this account can write there, then try again"
  run mkdir -p "$DIR"
  if [ "$DRY_RUN" -eq 0 ]; then
    if [ "$UPDATING" -eq 1 ]; then
      EXIT_NOTE="actuator install: in-place update stopped; fix the issue above and re-run install.sh to resume"
    else
      EXIT_NOTE="actuator install: stopped; re-run install.sh to resume or remove $DIR for a clean start"
    fi
    # The status is read first, before anything else can change it. Ctrl-C, a closed terminal
    # and kill end the script through exit, so the trap cleans up after them too (dash runs no
    # EXIT trap for a signal it does not catch).
    trap 'on_exit "$?"' EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
  fi
  if [ "$UV_KEEP" -eq 1 ]; then
    say uv "reusing $DIR/bin/uv (uv $UV_VERSION)"
  else
    fetch_uv
  fi
  FAILED="the Python this installs could not be downloaded; check this computer's internet connection, then try again"
  if [ "$UPDATING" -eq 0 ] || [ ! -x "$DIR/bin/python" ]; then
    uv_venv --allow-existing --seed "$DIR"
  else
    say python "reusing existing environment at $DIR/bin/python"
  fi
  say step "2/$STEPS: Actuator and its training libraries"
  FAILED="the list of versions to install could not be written into $DIR; check that its disk has room, then try again"
  if [ -n "$CONSTRAINTS" ]; then
    run cp "$CONSTRAINTS" "$DIR/constraints.txt"
  elif [ "$WITH_UNSLOTH" -eq 1 ]; then
    run "$DIR/bin/uv" export --frozen --project "$SOURCE" --no-hashes --no-emit-workspace \
      --all-extras --no-extra vllm-export --no-extra safeagents --no-extra harness \
      --quiet -o "$DIR/constraints.txt"
  else
    run "$DIR/bin/uv" export --frozen --project "$SOURCE" --no-hashes --no-emit-workspace \
      --all-extras --no-extra vllm-export --no-extra unsloth --quiet -o "$DIR/constraints.txt"
  fi
  case $TAG in
    cu12*)
      echo "  + keep the lines of $DIR/constraints.txt that do not start with cuda- or nvidia-"
      if [ "$DRY_RUN" -eq 0 ]; then
        grep -v -E '^(cuda|nvidia)-' "$DIR/constraints.txt" >"$DIR/constraints.$TAG" || die "$FAILED"
        mv "$DIR/constraints.$TAG" "$DIR/constraints.txt" || die "$FAILED"
      fi ;;
    rocm*)
      echo "  + keep the lines of $DIR/constraints.txt that do not start with cuda-, nvidia-, or triton"
      if [ "$DRY_RUN" -eq 0 ]; then
        grep -v -E '^(cuda|nvidia)-|^triton([=<>! ]|$)' "$DIR/constraints.txt" >"$DIR/constraints.$TAG" || die "$FAILED"
        mv "$DIR/constraints.$TAG" "$DIR/constraints.txt" || die "$FAILED"
      fi ;;
  esac
  FAILED="Actuator and its training libraries could not be downloaded and installed; check this computer's internet connection and that its disk has room, then try again"
  set -- "$DIR/bin/uv" pip install --python "$DIR/bin/python"
  [ -z "$TAG" ] || set -- "$@" "--torch-backend=$TAG"
  set -- "$@" -c "$DIR/constraints.txt"
  case $SRC_MODE in
    checkout_split)
      EXTRAS_NO_APP=$(printf '%s' ",$EXTRAS," | sed 's/,app,/,/g; s/^,//; s/,$//')
      if [ -n "$EXTRAS_NO_APP" ]; then
        set -- "$@" "actuator-train[$EXTRAS_NO_APP] @ $SOURCE" "actuator-studio @ $SOURCE/studio"
      else
        set -- "$@" "actuator-train @ $SOURCE" "actuator-studio @ $SOURCE/studio"
      fi ;;
    wheel)
      set -- "$@" --find-links "$(dirname "$SOURCE")" "actuator-train[$EXTRAS] @ $SOURCE" ;;
    pypi)
      SPEC_VER=${SOURCE#actuator-train}
      set -- "$@" "actuator-train[$EXTRAS]$SPEC_VER" ;;
    *)
      set -- "$@" "actuator-train[$EXTRAS] @ $SOURCE" ;;
  esac
  run "$@"

  say step "3/$STEPS: the tools beside Actuator: $EXTRA"
  # -I: the Actuator just installed, never a checkout in the folder this runs from. Running this
  # script asks for the download, from GitHub, as it asks for every package above, so the Hugging
  # Face offline switches (which stop an export fetching the tools unasked) do not apply here.
  FAILED="llama.cpp's export tools could not be downloaded and checked; check this computer's internet connection and that its disk has room, then try again"
  run env HF_HUB_OFFLINE=0 ACTUATOR_OFFLINE=0 "$DIR/bin/python" -I -m actuator.actuators._gguf_tools
  if [ "$DRY_RUN" -eq 0 ] && [ "$OS" = Linux ] && [ -x "$GGUF/bin/llama-quantize" ]; then
    OUT=$("$GGUF/bin/llama-quantize" 2>&1 || echo "exit status $?")
    case $OUT in *usage:*) ;; *) say gguf "llama-quantize does not start on this computer ($(printf '%s\n' "$OUT" | head -n 1)), and actuator export --gguf needs it; install the package that brings what it lacks (for libgomp.so.1, libgomp1 on Debian and Ubuntu, libgomp on Fedora)" ;; esac
  fi

  if [ "$WITH_LLMCOMPRESSOR" -eq 1 ] || [ "$WITH_HERETIC" -eq 1 ] || [ "$WITH_UNSLOTH" -eq 1 ]; then
    TORCH=VERSION
    if [ "$DRY_RUN" -eq 0 ]; then
      FAILED="the installed torch's version could not be read from $DIR/bin/python; verify $DIR/bin/python or re-run install.sh"
      TORCH=$("$DIR/bin/python" -c 'from importlib.metadata import version; print(version("torch"))') ||
        die "$FAILED"
    fi
  fi
  if [ "$WITH_LLMCOMPRESSOR" -eq 1 ]; then
    FAILED="llm-compressor could not be downloaded and installed; check this computer's internet connection and that its disk has room, then try again"
    uv_venv --allow-existing "$DIR/llm-compressor"
    run "$DIR/bin/uv" pip install --python "$DIR/llm-compressor/bin/python" \
      ${TAG:+"--torch-backend=$TAG"} "llmcompressor==$LLMCOMPRESSOR" "torch==$TORCH"
  fi
  if [ "$WITH_HERETIC" -eq 1 ]; then
    FAILED="heretic could not be downloaded and installed; check this computer's internet connection and that its disk has room, then try again"
    uv_venv --allow-existing "$DIR/heretic"
    run "$DIR/bin/uv" pip install --python "$DIR/heretic/bin/python" ${TAG:+"--torch-backend=$TAG"} \
      "heretic-llm @ https://github.com/p-e-w/heretic/archive/$HERETIC_COMMIT.zip" "torch==$TORCH"
  fi
  if [ "$WITH_UNSLOTH" -eq 1 ]; then
    FAILED="Unsloth could not be downloaded and installed; check this computer's internet connection and that its disk has room, then try again"
    uv_venv --allow-existing "$DIR/unsloth"
    # The versions: the lock's Unsloth side (uv export of the extras installed there, the one
    # route to them, as for Actuator's own above), or, with no lock to read, the newest releases
    # Unsloth takes. Either way beside the torch build Actuator's own environment runs, which
    # fits this machine's driver and comes from uv's cache: the torch build's own packages
    # (torch, torchvision, torchaudio, triton, the CUDA runtime's) follow it, not the lock's
    # Unsloth side, as the CUDA 12 route lets them follow the build for Actuator's own above.
    US_PIN=
    if [ -n "$UNSLOTH_CONSTRAINTS" ]; then
      run cp "$UNSLOTH_CONSTRAINTS" "$DIR/unsloth/constraints.txt"
      US_PIN=1
    elif [ -d "$SOURCE" ] && [ -f "$SOURCE/uv.lock" ]; then
      set -- "$DIR/bin/uv" export --frozen --project "$SOURCE" --no-hashes --no-emit-workspace
      for extra in $(printf '%s' "$US_EXTRAS" | tr ',' ' '); do set -- "$@" --extra "$extra"; done
      run "$@" --quiet -o "$DIR/unsloth/constraints.txt"
      US_PIN=1
    fi
    if [ -n "$US_PIN" ]; then
      echo "  + keep the lines of $DIR/unsloth/constraints.txt that do not start with torch, torchvision, torchaudio, triton, cuda- or nvidia-"
      if [ "$DRY_RUN" -eq 0 ]; then
        grep -v -E '^(torch|torchvision|torchaudio|triton)([=<>! ]|$)|^(cuda|nvidia)-' "$DIR/unsloth/constraints.txt" >"$DIR/unsloth/constraints.torch" || die "$FAILED"
        mv "$DIR/unsloth/constraints.torch" "$DIR/unsloth/constraints.txt" || die "$FAILED"
      fi
    fi
    set -- "$DIR/bin/uv" pip install --python "$DIR/unsloth/bin/python"
    [ -z "$TAG" ] || set -- "$@" "--torch-backend=$TAG"
    [ -z "$US_PIN" ] || set -- "$@" -c "$DIR/unsloth/constraints.txt"
    case $SRC_MODE in
      wheel)
        set -- "$@" --find-links "$(dirname "$SOURCE")" "actuator-train[$US_EXTRAS] @ $SOURCE" ;;
      pypi)
        SPEC_VER=${SOURCE#actuator-train}
        set -- "$@" "actuator-train[$US_EXTRAS]$SPEC_VER" ;;
      *)
        set -- "$@" "actuator-train[$US_EXTRAS] @ $SOURCE" ;;
    esac
    set -- "$@" "torch==$TORCH"
    run "$@"
    # An Unsloth an earlier release installed in Actuator's own environment: the engine now runs
    # the one above, and Actuator's own TRL is newer than that one takes.
    FAILED="the Unsloth an earlier release installed in $DIR could not be removed from it; remove it with $DIR/bin/uv pip uninstall --python $DIR/bin/python unsloth unsloth_zoo"
    if [ "$DRY_RUN" -eq 1 ]; then
      echo "  + remove unsloth and unsloth_zoo from $DIR, where an earlier release installed them"
    else
      LEFT=
      for old in unsloth unsloth_zoo; do
        if "$DIR/bin/uv" pip show --python "$DIR/bin/python" "$old" >/dev/null 2>&1; then
          LEFT="$LEFT $old"
        fi
      done
      # shellcheck disable=SC2086 # the names, one word each
      [ -z "$LEFT" ] || run "$DIR/bin/uv" pip uninstall --python "$DIR/bin/python" $LEFT
    fi
  fi

  [ "$DRY_RUN" -eq 0 ] || { echo "Dry run: nothing was downloaded or installed."; exit 0; }
  say step "$STEPS/$STEPS: done"
  echo
  echo "Installed in $DIR. Start either way (README.md, \"1. Visual Web UI or Desktop App\" and \"2. One-Command CLI\"):"
  echo
  echo "  the app:           '$DIR/bin/actuator' ui"
  echo "  the command line:  '$DIR/bin/actuator' train my-data.jsonl"
}

main "$@"

#!/bin/sh
# Actuator installer. Puts a pinned uv, a uv-managed Python and Actuator, with
# the torch build and the extras that fit this machine at the versions uv.lock records, and
# llama.cpp's GGUF converter and llama-quantize for `actuator export --gguf`, into one
# directory, and prints each choice with its reason. Two environments of their own are placed
# beside the GGUF toolchain only when asked: llm-compressor's (--with-llmcompressor, for
# `actuator export --vllm`) and heretic's (--with-heretic, for `actuator abliterate`). Unsloth's
# engine joins Actuator's own environment only when asked too (--with-unsloth, for `actuator train
# --engine unsloth`; x86_64 Linux with an NVIDIA GPU), and so does Harbor, which runs a task set's
# tasks in their containers (--with-harbor, for `actuator train harbor:<task set>`; Linux, with
# Docker, which it neither installs nor starts). It changes nothing outside that directory
# (no PATH or shell-profile edits) apart from uv's download cache, sends no telemetry, and uses the network only for uv's installer, the Python
# build uv downloads, the package indexes (PyPI, download.pytorch.org), the Actuator source,
# and llama.cpp's pinned release and heretic's pinned commit on GitHub.
# Uninstall: delete the directory.
#
#   sh install.sh --source PATH_OR_URL [--constraints FILE] [--dir DIR]
#                 [--with-llmcompressor] [--with-heretic] [--with-unsloth] [--with-harbor]
#                 [--dry-run]
#
# The torch build is detected from this machine; on Linux UV_TORCH_BACKEND=cu130, cu128, cu126,
# rocm6.3 (or rocm*), or cpu names one instead, for an install made where its GPUs are not
# (Dockerfile), and any other value leaves the detection to choose. Re-running against an
# existing Actuator environment updates it in place (adding extras or upgrading Actuator)
# without deleting the environment. On a Mac no build is passed to uv, which reads
# UV_TORCH_BACKEND itself where it is set.
#
# POSIX sh rather than bash: `curl ... | sh` runs it under dash on Debian and Ubuntu. The
# work is one function called on the last line, so a truncated download runs nothing.
set -eu

# --source is required: Actuator installs from a clone of
# https://github.com/IluvatarLabs/actuator, a wheel, or a wheel's URL (its PyPI distribution
# name is `actuator-train`; `actuator` on PyPI is an unrelated project), so there is no default.
SOURCE=
# The pinned uv release (github.com/astral-sh/uv/releases); its versioned
# installer verifies the binary's sha256 where sha256sum is present.
UV_VERSION=0.13.1
# Within pyproject.toml's requires-python (>=3.11); the version Actuator is tested with
# (README.md), and the one scripts/clean_install_check.sh prefers.
PYTHON=3.12
# llama.cpp's stable release v0.7.0 (github.com/ggml-org/llama.cpp/releases)
# is its build b11669, commit 620d222. Its converter (convert_hf_to_gguf.py, conversion/ and
# gguf-py) runs under Actuator's own Python, as Unsloth's and Axolotl's exports run it: llama.cpp's
# requirements pin transformers 4.57.6, which cannot read the tokenizer files the training stack's
# transformers 5 writes, and [trl] installs everything the converter imports. Its llama-quantize
# comes prebuilt. Each binary archive's sha256 is the one GitHub publishes for the release asset
# (the release page; the API's `digest`).
LLAMA_CPP=b11669
LLAMA_CPP_COMMIT=620d2225cc436ab0b001e3200e590e3b286ef9ab
# The opt-in environments, each called by Actuator as a separate program. llm-compressor cannot
# share Actuator's environment: 0.14.0.1, the current release on PyPI, requires
# compressed-tensors==0.19.0, where vLLM 0.30.0 requires compressed-tensors==0.17.0 (its
# accelerate>=1.15.0 does not conflict: [trl] pins 1.15). heretic runs from the commit that
# added its headless mode (0146b27; unreleased on PyPI, whose heretic-llm 1.4.0
# predates it), fetched as GitHub's archive of that commit, like [grammar]'s in pyproject.toml,
# so no git is needed.
LLMCOMPRESSOR=0.14.0.1
HERETIC_COMMIT=0146b2760f42cf2c70d6c213b4aa5c916c5cb911
DIR=actuator-env
CONSTRAINTS=
WITH_LLMCOMPRESSOR=0
WITH_HERETIC=0
WITH_UNSLOTH=0
WITH_HARBOR=0
DRY_RUN=0
# What failed, in plain words with what to do, said by `die` when a command `run` runs fails: each
# step sets it before its commands, so every failure ends on one `actuator install:` sentence, for
# the command line and the app alike, after the program's own output.
FAILED="the install stopped"
USAGE="usage: sh install.sh --source PATH_OR_URL [--constraints FILE] [--dir DIR] [--with-llmcompressor] [--with-heretic] [--with-unsloth] [--with-harbor] [--dry-run]"

die() { echo "actuator install: $*" >&2; exit 1; }
say() { printf '  %-10s %s\n' "$1" "$2"; }
# Megabytes (10^6 bytes) as gigabytes, to the nearest tenth.
gb() { t=$(( ($1 + 50) / 100 )); echo "$((t / 10)).$((t % 10))"; }
# A file's sha256: coreutils' sha256sum on Linux, shasum on macOS.
sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}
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

main() {
  while [ $# -gt 0 ]; do
    case $1 in
      --dir) DIR=${2:?--dir needs a directory}; shift 2 ;;
      --source) SOURCE=${2:?--source needs a wheel, a checkout or a URL}; shift 2 ;;
      --constraints) CONSTRAINTS=${2:?--constraints needs a file}; shift 2 ;;
      --with-llmcompressor) WITH_LLMCOMPRESSOR=1; shift ;;
      --with-heretic) WITH_HERETIC=1; shift ;;
      --with-unsloth) WITH_UNSLOTH=1; shift ;;
      --with-harbor) WITH_HARBOR=1; shift ;;
      --dry-run) DRY_RUN=1; shift ;;
      -h|--help) echo "$USAGE"; exit 0 ;;
      *) echo "$USAGE" >&2; exit 2 ;;
    esac
  done
  [ -n "$SOURCE" ] || die "give --source: the path of a clone of https://github.com/IluvatarLabs/actuator (. from inside it), a wheel, or a wheel's URL"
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
  case $SOURCE in
    *://*) KIND="a URL given with --source" ;;
    *) [ -e "$SOURCE" ] || die "source not found: $SOURCE"
       if [ -d "$SOURCE" ]; then SOURCE=$(cd "$SOURCE" && pwd)
       else SOURCE=$(cd "$(dirname "$SOURCE")" && pwd)/$(basename "$SOURCE"); fi
       KIND="a local path given with --source" ;;
  esac
  # The versions to install are the ones uv.lock records, never a fresh resolution per machine
  # (that can put datasets 4.8.5 on one platform and 5.0.1 on another). uv installs
  # a locked project through `uv sync`, which needs the project's source tree and has no
  # --torch-backend ("At present, --torch-backend is only available in the uv pip interface",
  # uv 0.13.1 docs/guides/integration/pytorch.md); so the lock is exported, uv's documented
  # route to other installs (docs/concepts/projects/export.md), and given to `uv pip install` as
  # constraints, which pin every package it installs and install nothing on their own
  # (docs/pip/compile.md, "Adding constraints"). A checkout carries its uv.lock; a wheel or a URL
  # carries none, so it is given a file exported from the uv.lock of the checkout it was built from.
  if [ -n "$CONSTRAINTS" ]; then
    [ -f "$CONSTRAINTS" ] || die "constraints file not found: $CONSTRAINTS"
    CONSTRAINTS=$(cd "$(dirname "$CONSTRAINTS")" && pwd)/$(basename "$CONSTRAINTS")
    LOCK="the versions $CONSTRAINTS records (given with --constraints)"
  elif [ -d "$SOURCE" ] && [ -f "$SOURCE/uv.lock" ]; then
    LOCK="the versions $SOURCE/uv.lock records"
  else
    die "$SOURCE carries no uv.lock, so give the versions to install with --constraints FILE, a file exported from the uv.lock of the checkout it was built from (uv export --frozen --no-hashes --no-emit-project --all-extras --no-extra heretic --no-extra vllm-export -o FILE)"
  fi

  # The backend, detected before any Python exists. torch 2.13's stable builds: CUDA 12.6 and
  # 13.0 (pytorch RELEASE.md on main, Release Compatibility Matrix), macosx_14_0_arm64 on
  # PyPI, and CPU; Linux wheels are manylinux_2_28. The GPUs each CUDA build carries kernels
  # for, SASS only (pytorch v2.13.0 .ci/manywheel/build_env_setup.py:72-89):
  #   x86_64:  cu130 sm_75-sm_120   cu126 sm_50-sm_90
  #   aarch64: cu130 sm_80-sm_120   cu126 sm_80, sm_90
  # A CUDA 12 driver runs any 12.x build (NVIDIA's minor-version compatibility); 13.0 needs
  # R580+. Once an NVIDIA driver is found there is no CPU fallback: a CPU build on a GPU
  # machine would install cleanly and train far slower without saying why.
  # A route can be named instead of detected, with uv's own variable for the torch build,
  # UV_TORCH_BACKEND (`uv pip install --torch-backend`; its `auto` means detect, as here): for an
  # install made where its GPUs are not, a container image built without them (the Dockerfile).
  # Nothing is asked of a driver then, so the GPUs that run it must be ones that build covers.
  # Only a value that is one of this installer's Linux routes names one. On Linux any other
  # (uv's other builds, such as cu128) leaves the detection to choose, and the detected build is
  # passed to uv as --torch-backend, which uv takes over its variable. On a Mac the installer
  # passes uv no --torch-backend (the build is PyPI's default), so uv reads UV_TORCH_BACKEND
  # itself where it is set.
  # On every platform, beside the extras each branch below adds: the trainer, lm-eval, which
  # `--eval lm-eval:<task>` needs (pyproject.toml [eval]), and Optuna, which `actuator search` needs
  # ([search]), so the flags the README shows work with no further step.
  OS=$(uname -s) ARCH=$(uname -m) TAG="" EXTRAS=trl,eval,search,app VLLM_INDEX=""
  EXTRAS_WHY="the trainer (TRL, transformers, torch), lm-eval (for --eval lm-eval:<task>), Optuna (for actuator search), and the Web UI server (FastAPI, Uvicorn for actuator ui)"
  NVSMI=$(command -v nvidia-smi || true)
  if [ -z "$NVSMI" ] && [ -x /usr/lib/wsl/lib/nvidia-smi ]; then NVSMI=/usr/lib/wsl/lib/nvidia-smi; fi
  NAMED=auto
  case $OS:${UV_TORCH_BACKEND:-} in
    Linux:cu130|Linux:cu128|Linux:cu126|Linux:cpu) NAMED=$UV_TORCH_BACKEND ;;
    Linux:rocm) NAMED=rocm6.3 ;;
    Linux:rocm*) NAMED=$UV_TORCH_BACKEND ;;
  esac
  MIN130=75 MIN126=50
  if [ "$ARCH" = aarch64 ]; then MIN130=80 MIN126=80; fi
  if [ "$NAMED" != auto ]; then
    case $NAMED in
      cpu) TAG=cpu
         say backend "cpu: as UV_TORCH_BACKEND names it"
         say torch "cpu, https://download.pytorch.org/whl/cpu: the CPU-only build" ;;
      rocm*) TAG=$NAMED
         WHY="PyTorch ROCm build requested via UV_TORCH_BACKEND"
         say backend "rocm: AMD ROCm ($TAG) on $ARCH, as UV_TORCH_BACKEND names it"
         say torch "$TAG, https://download.pytorch.org/whl/$TAG: $WHY" ;;
      *) TAG=$NAMED
         WHY="torch's CUDA build UV_TORCH_BACKEND names; no NVIDIA driver is asked here, so the GPUs that run it need what this build needs (cu130: a CUDA 13 driver and sm_$MIN130-sm_120 GPUs; cu126/cu128: a CUDA 12 driver and sm_$MIN126-sm_90 GPUs)"
         say backend "cuda: $NAMED on $ARCH, as UV_TORCH_BACKEND names it" ;;
    esac
  elif [ "$OS" = Darwin ]; then
    [ "$ARCH" = arm64 ] || die "torch 2.13's only macOS wheel is for Apple Silicon (macosx_14_0_arm64); this shell reports $ARCH (an Intel Mac, or a Rosetta shell)"
    MACOS=$(sw_vers -productVersion)
    [ "${MACOS%%.*}" -ge 14 ] || die "torch 2.13's only macOS wheel needs macOS 14 or newer (macosx_14_0_arm64); this Mac runs $MACOS"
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
      die "no torch 2.13 CUDA build fits (on $ARCH, cu130 needs a CUDA 13 driver and sm_$MIN130-sm_120 GPUs; cu126 a CUDA 12 driver and sm_$MIN126-sm_90 GPUs); update the NVIDIA driver, then try again"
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
    # Detect AMD ROCm runtime (KFD device, rocm-smi, or /opt/rocm) for clean ROCm PyTorch routing.
    ROCM_VER=
    if [ "$OS" = Linux ] && { [ -e /dev/kfd ] || command -v rocm-smi >/dev/null 2>&1 || [ -r /opt/rocm/.info/version ]; }; then
      if [ -r /opt/rocm/.info/version ]; then
        ROCM_VER=$(cut -d- -f1 /opt/rocm/.info/version | cut -d. -f1-2)
      fi
      case "$ROCM_VER" in
        6.2|6.3|6.4) TAG="rocm$ROCM_VER" ;;
        *) TAG="rocm6.3" ;;
      esac
      say backend "rocm: AMD GPU with ROCm runtime detected (${ROCM_VER:-default -> $TAG})"
      say torch "$TAG, https://download.pytorch.org/whl/$TAG: PyTorch ROCm build for AMD GPUs"
    else
      TAG=cpu
      case $VENDORS in
        *0x1002*) say backend "cpu: AMD GPU (PCI vendor 0x1002) detected without ROCm (/dev/kfd or rocm-smi not found); install ROCm or set UV_TORCH_BACKEND=rocm6.3 for GPU acceleration" ;;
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
    # Install vLLM for BOTH CUDA 12.x and CUDA 13.x (no CUDA 13.0 R580+ hard gate).
    if [ "$TAG" = cu130 ]; then
      EXTRAS=$EXTRAS,vllm EXTRAS_WHY="$EXTRAS_WHY; vLLM for GRPO generation (CUDA 13.0 wheel)"
    else
      EXTRAS=$EXTRAS,vllm
      VLLM_INDEX="https://wheels.vllm.ai/$TAG"
      EXTRAS_WHY="$EXTRAS_WHY; vLLM for GRPO generation (CUDA 12 wheel index $VLLM_INDEX)"
    fi ;;
  esac
  # Unsloth's engine only when asked. It trains on NVIDIA GPUs, and its extra installs on x86_64
  # Linux alone: unsloth_zoo needs torchao, which PyTorch's CUDA indexes publish for x86_64 only
  # (pyproject.toml, [unsloth]). Asked for anywhere else, it stops here, before any download.
  if [ "$WITH_UNSLOTH" -eq 1 ]; then
    case "$OS-$ARCH-$TAG" in
      Linux-x86_64-cu*) EXTRAS=$EXTRAS,unsloth EXTRAS_WHY="$EXTRAS_WHY; Unsloth's engine, asked for with --with-unsloth (actuator train --engine unsloth trains on it)" ;;
      *) die "--with-unsloth: Unsloth's engine trains on NVIDIA GPUs and installs on x86_64 Linux only (its unsloth_zoo needs torchao, which PyTorch's CUDA indexes publish for x86_64 alone), and this machine is $OS $ARCH${TAG:+ with the $TAG backend}; run again without --with-unsloth" ;;
    esac
  fi
  # Harbor only when asked. TRL plays a task set's tasks through it, each in its own container
  # under Docker, on Linux here (pyproject.toml, [harbor]); asked for anywhere else, it stops here,
  # before any download. Docker is the user's to install and start: where it is not on PATH that
  # is said, and the install goes on, since training on a task set is the one thing that needs it.
  if [ "$WITH_HARBOR" -eq 1 ]; then
    [ "$OS" = Linux ] || die "--with-harbor: a task set's tasks run in containers on Linux only, and this machine is $OS $ARCH; run again without --with-harbor"
    EXTRAS=$EXTRAS,harbor EXTRAS_WHY="$EXTRAS_WHY; Harbor, asked for with --with-harbor (actuator train harbor:<task set> runs each task in its container through it)"
    command -v docker >/dev/null 2>&1 || say docker "not on PATH: a task set's tasks run in Docker containers, which this installer neither installs nor starts; install Docker (docs.docker.com/engine/install) before training on one"
  fi
  say extras "$EXTRAS: $EXTRAS_WHY"
  # llama-quantize runs on the CPU, so the CPU build is the one for every backend.
  case "$OS-$ARCH" in
    Darwin-arm64) LLAMA_ASSET=llama-$LLAMA_CPP-bin-macos-arm64.tar.gz
      LLAMA_SHA256=dbed55493d72bc1ba2babc8770d669c2289b5bc4ee9fb2a4dfc158d45b7d13fd ;;
    Linux-x86_64) LLAMA_ASSET=llama-$LLAMA_CPP-bin-ubuntu-x64.tar.gz
      LLAMA_SHA256=cf07c1c112d709bd67e522017471de57ed0ec8bea031d732c5422351c07f65ac ;;
    Linux-aarch64) LLAMA_ASSET=llama-$LLAMA_CPP-bin-ubuntu-arm64.tar.gz
      LLAMA_SHA256=9ac6fda2058d35677608a06f751a50122ddfa4ce0ddb7f084466b8e79b6d4a99 ;;
    *) LLAMA_ASSET="" LLAMA_SHA256="" ;;
  esac
  GGUF=$DIR/llama.cpp
  if [ -n "$LLAMA_ASSET" ]; then
    say gguf "llama.cpp $LLAMA_CPP (release v0.7.0) in $GGUF, for actuator export --gguf: its converter, run by Actuator's own Python, and its prebuilt llama-quantize ($LLAMA_ASSET)"
  else
    say gguf "none: llama.cpp publishes no prebuilt llama-quantize for $OS $ARCH; actuator export --gguf will need --converter"
  fi
  if [ "$WITH_LLMCOMPRESSOR" -eq 1 ]; then
    say compressor "llm-compressor $LLMCOMPRESSOR in $DIR/llm-compressor, an environment of its own (its pins cannot share Actuator's), for actuator export --vllm"
  fi
  if [ "$WITH_HERETIC" -eq 1 ]; then
    say heretic "heretic at commit $HERETIC_COMMIT (its headless mode) in $DIR/heretic, an environment of its own, for actuator abliterate"
  fi
  say lock "$LOCK, so every machine installs the same ones (kept in $DIR/constraints.txt)"
  # The one place the torch-backend routing overrides the lock. uv.lock records PyPI's torch
  # 2.13.0, which is the CUDA 13.0 build: its CUDA requirements are the cu130 index's, word for
  # word (cuda-toolkit 13.0.3, cuda-bindings >=13.0.3, nvidia-*-cu13). The cu126 build pins
  # cuda-toolkit 12.6.3 and cuda-bindings <13 instead, which the lock's pins would refuse, so on
  # cu126 the CUDA runtime's own packages follow torch's build; every other version is the lock's.
  # Elsewhere the routing needs no override: `==2.13.0` admits 2.13.0+cu130 and 2.13.0+cpu (PEP
  # 440 ignores a local label the specifier omits), and torchao, triton, torchvision, torchaudio
  # and xformers sit on the PyTorch indexes at the locked versions (their listings).
  case $TAG in
    cu12*) say lock "except the CUDA 13 runtime packages (cuda-*, nvidia-*) and vllm local wheel tag: torch's $TAG build and vLLM's $TAG wheel index resolve compatible CUDA 12 wheels" ;;
    rocm*) say lock "except CUDA-only packages (cuda-*, nvidia-*, triton): PyTorch's $TAG index provides the ROCm runtime and pytorch-triton-rocm" ;;
  esac
  # uv runs `install_name_tool -id` on each Python it downloads and only warns if that fails (uv
  # 0.13.1 crates/uv-python-discovery/src/installation.rs:366-368,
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
  say uv "$UV_VERSION, pinned, in $DIR/bin, from https://astral.sh/uv/$UV_VERSION/install.sh"
  say source "$SOURCE ($KIND)"
  say directory "$DIR, with pip in $DIR/bin, for adding extras later"

  # What this route downloads, in MB, before anything does: the wheels uv.lock records for the
  # packages each route installs, summed from the sizes the lock records for that platform's
  # wheels (Python 3.12), plus about 100 MB of uv, Python and llama.cpp. cu130: 4,109 MB of
  # wheels on aarch64, 4,075 on x86_64 (torch 527, its CUDA 13 libraries 2,329, vLLM 315). The
  # lock records PyPI's torch, the CUDA 13.0 build, so cu126 and cpu, whose torch comes from
  # PyTorch's index, are the lock's other packages (469 and 213 MB) plus torch's cu126 wheel
  # (844 MB on x86_64, the index's listing) and the lock's CUDA 13 libraries (2,001 MB) in place
  # of the CUDA 12.6 ones it pins; and plus PyTorch's CPU build at the size of the lock's own CPU
  # build of the same release (122 MB, PyPI's win_amd64 wheel). macOS: 350 MB of wheels (mlx-metal
  # is larger for macOS 26 than for 14 and 15). Unsloth's engine adds 46 MB and Harbor 58 (the
  # lock); llm-compressor's and heretic's environments take torch from uv's cache and resolve
  # their own few packages afresh, about 100 MB each at most.
  case $TAG in
    cu130) DOWNLOAD=4210 ;;
    cu12*) DOWNLOAD=3750 ;;
    rocm*) DOWNLOAD=3500 ;;
    cpu) DOWNLOAD=440 ;;
    '') DOWNLOAD=430 ;;
  esac
  [ "$WITH_UNSLOTH" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 50))
  [ "$WITH_HARBOR" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 60))
  [ "$WITH_LLMCOMPRESSOR" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 100))
  [ "$WITH_HERETIC" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 100))
  if [ "$UPDATING" -eq 1 ]; then
    # Incremental update reuses installed torch/CUDA wheels; only check space for new extras.
    DOWNLOAD=250
    [ "$WITH_UNSLOTH" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 50))
    [ "$WITH_HARBOR" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 60))
    [ "$WITH_LLMCOMPRESSOR" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 150))
    [ "$WITH_HERETIC" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 150))
  fi
  # At most that much: a second install (an update) reuses what uv's cache already holds.
  say download "up to about $(gb "$DOWNLOAD") GB"
  # On disk it takes about twice that: uv's cache holds the packages unpacked (5.1 GB after a
  # [trl,cuda] CUDA install, whose download the lock puts at 2.96 GB), and the environment
  # hard-links into that cache where the two share a filesystem and copies it where they do
  # not, so the filesystem of --dir holds about that much either way. Checked there with
  # POSIX df: the first existing directory on the way to --dir, and its Available column, the
  # one before the Capacity percentage (a name or a mount point may hold spaces).
  NEED=$((DOWNLOAD * 2))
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
  EXTRA=
  [ -z "$LLAMA_ASSET" ] || EXTRA="llama.cpp's GGUF converter and llama-quantize"
  [ "$WITH_LLMCOMPRESSOR" -eq 0 ] || EXTRA="${EXTRA:+$EXTRA, }llm-compressor"
  [ "$WITH_HERETIC" -eq 0 ] || EXTRA="${EXTRA:+$EXTRA, }heretic"
  STEPS=3
  [ -z "$EXTRA" ] || STEPS=4

  command -v curl >/dev/null 2>&1 || die "curl is needed to fetch uv"
  say step "1/$STEPS: the installer and Python"
  FAILED="$DIR could not be created; check that this account can write there, then try again"
  run mkdir -p "$DIR"
  if [ "$DRY_RUN" -eq 0 ]; then
    if [ "$UPDATING" -eq 1 ]; then
      trap '[ $? -eq 0 ] || echo "actuator install: in-place update stopped; fix the issue above and re-run install.sh to resume" >&2' EXIT
    else
      trap '[ $? -eq 0 ] || echo "actuator install: stopped; re-run install.sh to resume or remove $DIR for a clean start" >&2' EXIT
    fi
  fi
  FAILED="the installer's own tools and Python could not be downloaded; check this computer's internet connection, then try again"
  if [ "$UPDATING" -eq 0 ] || [ ! -x "$DIR/bin/uv" ]; then
    run curl -LsSf -o "$DIR/uv-installer.sh" "https://astral.sh/uv/$UV_VERSION/install.sh"
    run env UV_INSTALL_DIR="$DIR/bin" UV_UNMANAGED_INSTALL="$DIR/bin" sh "$DIR/uv-installer.sh"
    run rm "$DIR/uv-installer.sh"
  else
    say uv "reusing existing $DIR/bin/uv"
  fi
  if [ "$UPDATING" -eq 0 ] || [ ! -x "$DIR/bin/python" ]; then
    uv_venv --allow-existing --seed "$DIR"
  else
    say python "reusing existing environment at $DIR/bin/python"
  fi
  say step "2/$STEPS: Actuator and its training libraries"
  FAILED="the list of versions to install could not be written into $DIR; check that its disk has room, then try again"
  if [ -n "$CONSTRAINTS" ]; then
    run cp "$CONSTRAINTS" "$DIR/constraints.txt"
  else
    run "$DIR/bin/uv" export --frozen --project "$SOURCE" --no-hashes --no-emit-project \
      --all-extras --no-extra heretic --no-extra vllm-export --quiet -o "$DIR/constraints.txt"
  fi
  case $TAG in
    cu12*)
      echo "  + keep the lines of $DIR/constraints.txt that do not start with cuda-, nvidia-, or vllm"
      if [ "$DRY_RUN" -eq 0 ]; then
        grep -v -E '^(cuda|nvidia)-|^vllm([=<>! ]|$)' "$DIR/constraints.txt" >"$DIR/constraints.$TAG" || die "$FAILED"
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
  if [ -n "$VLLM_INDEX" ]; then
    run "$DIR/bin/uv" pip install --python "$DIR/bin/python" "--torch-backend=$TAG" \
      --extra-index-url "$VLLM_INDEX" --index-strategy unsafe-best-match \
      -c "$DIR/constraints.txt" "actuator-train[$EXTRAS] @ $SOURCE"
  else
    run "$DIR/bin/uv" pip install --python "$DIR/bin/python" ${TAG:+"--torch-backend=$TAG"} \
      -c "$DIR/constraints.txt" "actuator-train[$EXTRAS] @ $SOURCE"
  fi

  [ -z "$EXTRA" ] || say step "3/$STEPS: the tools beside Actuator: $EXTRA"
  if [ -n "$LLAMA_ASSET" ]; then
    if [ "$UPDATING" -eq 1 ] && [ -x "$GGUF/bin/llama-quantize" ] && [ -f "$GGUF/convert/convert_hf_to_gguf.py" ]; then
      say gguf "reusing existing llama.cpp toolchain in $GGUF"
    else
      FAILED="llama.cpp's export tools could not be downloaded; check this computer's internet connection and that its disk has room, then try again"
      run mkdir -p "$GGUF/bin" "$GGUF/convert"
      run curl -LsSf -o "$GGUF/bin.tar.gz" \
        "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_CPP/$LLAMA_ASSET"
      if [ "$DRY_RUN" -eq 0 ] && [ "$(sha256 "$GGUF/bin.tar.gz")" != "$LLAMA_SHA256" ]; then
        die "$LLAMA_ASSET does not match the sha256 its release publishes ($LLAMA_SHA256): the download is damaged or was altered"
      fi
      run tar -xzf "$GGUF/bin.tar.gz" -C "$GGUF/bin" --strip-components=1
      run rm "$GGUF/bin.tar.gz"
      if [ "$DRY_RUN" -eq 0 ] && [ "$OS" = Linux ]; then
        OUT=$("$GGUF/bin/llama-quantize" 2>&1 || echo "exit status $?")
        case $OUT in *usage:*) ;; *) say gguf "llama-quantize does not start on this computer ($(printf '%s\n' "$OUT" | head -n 1)), and actuator export --gguf needs it; install the package that brings what it lacks (for libgomp.so.1, libgomp1 on Debian and Ubuntu, libgomp on Fedora)" ;; esac
      fi
      run curl -LsSf -o "$GGUF/src.tar.gz" \
        "https://github.com/ggml-org/llama.cpp/archive/$LLAMA_CPP_COMMIT.tar.gz"
      SRC=llama.cpp-$LLAMA_CPP_COMMIT
      run tar -xzf "$GGUF/src.tar.gz" -C "$GGUF/convert" --strip-components=1 \
        "$SRC/convert_hf_to_gguf.py" "$SRC/conversion" "$SRC/gguf-py"
      run rm "$GGUF/src.tar.gz"
    fi
  fi

  if [ "$WITH_LLMCOMPRESSOR" -eq 1 ] || [ "$WITH_HERETIC" -eq 1 ]; then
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

  [ "$DRY_RUN" -eq 0 ] || { echo "Dry run: nothing was downloaded or installed."; exit 0; }
  say step "$STEPS/$STEPS: done"
  echo
  echo "Installed in $DIR. Start either way (README.md, \"1. Visual Web UI or Desktop App\" and \"2. One-Command CLI\"):"
  echo
  echo "  the app:           '$DIR/bin/actuator' ui"
  echo "  the command line:  '$DIR/bin/actuator' train my-data.jsonl"
}

main "$@"

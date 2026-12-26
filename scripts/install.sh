#!/bin/sh
# Actuator installer: puts a pinned uv, uv-managed Python, Actuator (at uv.lock versions), and
# llama.cpp GGUF tools into one directory without modifying PATH or shell profiles. Optional
# isolated venvs: --with-llmcompressor, --with-heretic, --with-unsloth (x86_64 Linux NVIDIA);
# optional in-env extras: --with-harbor, --with-harness. Supports Apple Silicon macOS 14+ and
# x86_64/aarch64 Linux (glibc >= 2.28). Uninstall: delete the directory.
#
#   sh install.sh --source PATH_OR_URL [--constraints FILE] [--dir DIR]
#                 [--with-llmcompressor] [--with-heretic] [--with-unsloth]
#                 [--unsloth-constraints FILE] [--with-harbor] [--with-harness] [--dry-run]
#
# On Linux, UV_TORCH_BACKEND=cu130|cu126|rocm7.2|rocm|cpu overrides GPU detection; other cu*/rocm*
# values fail fast. Re-running against an existing --dir updates it in place. POSIX sh (`curl | sh`
# runs under dash); all work runs from main() on the last line so truncated downloads do nothing.
set -eu

SOURCE=
# Keep UV_VERSION and uv_asset hashes synced with desktop/src-tauri/src/install.rs & deploy/Dockerfile.
UV_VERSION=0.13.5
UV_DOWNLOAD_LIMIT=900
PYTHON=3.12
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
FAILED="the install stopped"
USAGE="usage: sh install.sh --source PATH_OR_URL [--constraints FILE] [--dir DIR] [--with-llmcompressor] [--with-heretic] [--with-unsloth] [--unsloth-constraints FILE] [--with-harbor] [--with-harness] [--dry-run]"

die() { echo "actuator install: $*" >&2; exit 1; }
say() { printf '  %-10s %s\n' "$1" "$2"; }
gb() { t=$(( ($1 + 50) / 100 )); echo "$((t / 10)).$((t % 10))"; }

run() {
  printf '  +'
  for a in "$@"; do
    case $a in *' '*|*\[*|*\]*|*@*) printf " '%s'" "$a" ;; *) printf ' %s' "$a" ;; esac
  done
  echo
  if [ "$DRY_RUN" -eq 0 ]; then "$@" || die "$FAILED"; fi
}

# `uv venv` on managed Python; uses a failing install_name_tool stand-in on macOS without CLT.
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

sha256_of() {
  case $SHA in
    sha256sum) sha256sum <"$1" | awk '{ print $1 }' ;;
    shasum) shasum -a 256 <"$1" | awk '{ print $1 }' ;;
    openssl) openssl dgst -sha256 <"$1" | awk '{ print $NF }' ;;
  esac | tr 'ABCDEF' 'abcdef'
}

filter_constraints() {
  echo "  + keep the lines of $1 that do not match $2"
  if [ "$DRY_RUN" -eq 0 ]; then
    grep -v -E "$2" "$1" >"$1.filtered" || die "$FAILED"
    mv "$1.filtered" "$1" || die "$FAILED"
  fi
}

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
  # Create $DIR/bin only after SHA-256 passes so a failed download leaves $DIR re-runnable.
  FAILED="uv could not be unpacked into $DIR/bin; check that its disk has room, then try again"
  run tar -xzf "$UVTMP/$UV_ASSET" --no-same-owner -C "$UVTMP/unpack"
  run mkdir -p "$DIR/bin"
  for b in uvx uv; do
    run mv -f "$UVTMP/unpack/${UV_ASSET%.tar.gz}/$b" "$DIR/bin/$b"
  done
  run rm -rf "$UVTMP"
}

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
    *://*) KIND="a URL given with --source" ;;
    actuator-train|actuator-train'='*|actuator-train'<'*|actuator-train'>'*|actuator-train'~'*|actuator-train'!'*)
      KIND="a PyPI package spec given with --source"; SRC_MODE=pypi ;;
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

  if [ -n "$CONSTRAINTS" ]; then
    [ -f "$CONSTRAINTS" ] || die "constraints file not found: $CONSTRAINTS"
    CONSTRAINTS=$(cd "$(dirname "$CONSTRAINTS")" && pwd)/$(basename "$CONSTRAINTS")
    LOCK="the versions $CONSTRAINTS records (given with --constraints)"
  elif [ -d "$SOURCE" ] && [ -f "$SOURCE/uv.lock" ]; then
    LOCK="the versions $SOURCE/uv.lock records"
  else
    die "$SOURCE carries no uv.lock, so give the versions to install with --constraints FILE, a file exported from the uv.lock of the checkout it was built from (uv export --frozen --no-hashes --no-emit-workspace --all-extras --no-extra vllm-export --no-extra unsloth -o FILE)"
  fi

  OS=$(uname -s) ARCH=$(uname -m) TAG="" EXTRAS=trl,eval,search,app
  EXTRAS_WHY="the trainer (TRL, transformers, torch), lm-eval (for --eval lm-eval:<task>), Optuna (for actuator search), and Actuator Studio (actuator-studio, AGPL-3.0-only: FastAPI, Uvicorn, Web UI for actuator ui)"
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
    if [ "$TAG" = cu130 ]; then
      EXTRAS=$EXTRAS,vllm EXTRAS_WHY="$EXTRAS_WHY; vLLM for GRPO generation (CUDA 13.0 wheel)"
    else
      say vllm "left out: no vLLM release installs beside the $TAG build of the torch uv.lock records, so GRPO generates its answers with transformers here; with a CUDA 13 driver (R580 or newer) this installer picks the cu130 build, which has vLLM"
    fi ;;
  esac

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

  if [ "$WITH_HARNESS" -eq 1 ] || [ "$WITH_HARBOR" -eq 1 ]; then
    if [ "$WITH_HARNESS" -eq 1 ]; then
      H_EXTRA=harness H_DESC="Harness adapters, Harbor, guard proxy, and GEPA/SkillOpt optimizers, asked for with --with-harness (actuator-train[harness])"
    else
      H_EXTRA=harbor H_DESC="Harbor & OpenEnv, asked for with --with-harbor (actuator train harbor:<task set> runs each task in its container through it)"
    fi
    EXTRAS=$EXTRAS,$H_EXTRA
    if [ "$OS" = Darwin ]; then
      EXTRAS_WHY="$EXTRAS_WHY; $H_DESC (macOS supports frozen-weight harness refinement and validation; online GPU RL requires Linux CUDA)"
      say "$H_EXTRA" "macOS install: frozen-weight harness refinement and validation are supported here; online GPU RL requires Linux with CUDA"
    else
      EXTRAS_WHY="$EXTRAS_WHY; $H_DESC"
    fi
    command -v docker >/dev/null 2>&1 || say docker "not on PATH: container tasks run under Docker, which this installer neither installs nor starts; install Docker (docs.docker.com/engine/install) before running container tasks"
  fi

  say extras "$EXTRAS: $EXTRAS_WHY"
  GGUF=$DIR/llama.cpp
  say gguf "$GGUF, for actuator export --gguf: llama.cpp's converter, run by Actuator's own Python, and its prebuilt llama-quantize, at the release Actuator pins, every file checked against Actuator's list (Actuator fetches them on Linux and Apple Silicon Macs; it does not fetch the export tools on Windows yet, so there the file is made in WSL)"
  [ "$WITH_LLMCOMPRESSOR" -eq 0 ] || say compressor "llm-compressor $LLMCOMPRESSOR in $DIR/llm-compressor, an environment of its own (its pins cannot share Actuator's), for actuator export --vllm"
  [ "$WITH_HERETIC" -eq 0 ] || say heretic "heretic at commit $HERETIC_COMMIT (its headless mode) in $DIR/heretic, an environment of its own, for actuator abliterate"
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
  case $TAG in
    cu12*) say lock "except the CUDA 13 runtime packages (cuda-*, nvidia-*): torch's $TAG build brings its own CUDA 12 ones" ;;
    rocm*) say lock "except CUDA-only packages (cuda-*, nvidia-*, triton): torch's $TAG build brings ROCm's own libraries and triton-rocm" ;;
  esac

  # Avoid Apple's CLT dialog when /usr/bin/install_name_tool is only the stub.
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

  # Estimate worst-case download (MB) and disk space (2x download; 3x for fresh ROCm).
  if [ "$UPDATING" -eq 1 ]; then
    DOWNLOAD=250 ADDON_MB=150
  else
    ADDON_MB=100
    case $TAG in
      cu130) DOWNLOAD=4640 ;;
      cu12*) DOWNLOAD=4030 ;;
      rocm*) DOWNLOAD=6910 ;;
      cpu) DOWNLOAD=520 ;;
      '') DOWNLOAD=490 ;;
    esac
  fi
  [ "$WITH_UNSLOTH" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + 120))
  if [ "$WITH_HARNESS" -eq 1 ]; then DOWNLOAD=$((DOWNLOAD + 90))
  elif [ "$WITH_HARBOR" -eq 1 ]; then DOWNLOAD=$((DOWNLOAD + 60)); fi
  [ "$WITH_LLMCOMPRESSOR" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + ADDON_MB))
  [ "$WITH_HERETIC" -eq 0 ] || DOWNLOAD=$((DOWNLOAD + ADDON_MB))
  say download "up to about $(gb "$DOWNLOAD") GB"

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
    trap 'on_exit "$?"' EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
  fi
  if [ "$UV_KEEP" -eq 1 ]; then say uv "reusing $DIR/bin/uv (uv $UV_VERSION)"
  else fetch_uv; fi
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
  else
    run "$DIR/bin/uv" export --frozen --project "$SOURCE" --no-hashes --no-emit-workspace \
      --all-extras --no-extra vllm-export --no-extra unsloth --quiet -o "$DIR/constraints.txt"
  fi
  case $TAG in
    cu12*) filter_constraints "$DIR/constraints.txt" '^(cuda|nvidia)-' ;;
    rocm*) filter_constraints "$DIR/constraints.txt" '^(cuda|nvidia)-|^triton([=<>! ]|$)' ;;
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
    wheel) set -- "$@" --find-links "$(dirname "$SOURCE")" "actuator-train[$EXTRAS] @ $SOURCE" ;;
    pypi) set -- "$@" "actuator-train[$EXTRAS]${SOURCE#actuator-train}" ;;
    *) set -- "$@" "actuator-train[$EXTRAS] @ $SOURCE" ;;
  esac
  run "$@"

  say step "3/$STEPS: the tools beside Actuator: $EXTRA"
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
      filter_constraints "$DIR/unsloth/constraints.txt" \
        '^(torch|torchvision|torchaudio|triton)([=<>! ]|$)|^(cuda|nvidia)-'
    fi
    set -- "$DIR/bin/uv" pip install --python "$DIR/unsloth/bin/python"
    [ -z "$TAG" ] || set -- "$@" "--torch-backend=$TAG"
    [ -z "$US_PIN" ] || set -- "$@" -c "$DIR/unsloth/constraints.txt"
    case $SRC_MODE in
      wheel) set -- "$@" --find-links "$(dirname "$SOURCE")" "actuator-train[$US_EXTRAS] @ $SOURCE" ;;
      pypi) set -- "$@" "actuator-train[$US_EXTRAS]${SOURCE#actuator-train}" ;;
      *) set -- "$@" "actuator-train[$US_EXTRAS] @ $SOURCE" ;;
    esac
    set -- "$@" "torch==$TORCH"
    run "$@"
    # Remove any older unsloth/unsloth_zoo from the main environment now that $DIR/unsloth owns it.
    FAILED="the Unsloth installed in $DIR could not be removed from it; remove it with $DIR/bin/uv pip uninstall --python $DIR/bin/python unsloth unsloth_zoo"
    if [ "$DRY_RUN" -eq 1 ]; then
      echo "  + remove unsloth and unsloth_zoo from $DIR if previously installed there"
    else
      LEFT=
      for old in unsloth unsloth_zoo; do
        if "$DIR/bin/uv" pip show --python "$DIR/bin/python" "$old" >/dev/null 2>&1; then
          LEFT="$LEFT $old"
        fi
      done
      # shellcheck disable=SC2086 # package names, one word each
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

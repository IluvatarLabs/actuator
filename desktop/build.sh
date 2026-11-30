#!/bin/sh
# Builds Actuator's desktop app on this computer and publishes nothing: on a Mac, the disk image
# for Apple Silicon; on Linux, the Debian package for x86_64 (electron-builder builds for the
# system it runs on; dist/ holds the result).
#
#   sh build.sh [electron-builder options ...]
#
# First it puts in core/ what the app installs when it first starts, the three things
# `install.sh --source WHEEL --constraints FILE` takes: Actuator's wheel, built from this
# checkout; the versions uv.lock records, exported as constraints the way the installer asks for
# a wheel's; and the installer, scripts/install.sh. The app's version is set to the wheel's, so
# the two cannot differ. It needs uv and npm: Electron and electron-builder are installed into
# node_modules/ by `npm ci`, exactly as package-lock.json records them (npm's install from a
# committed lock, which refuses a lock that does not match package.json). Options after build.sh
# go to electron-builder as they are. A Debian package needs its maintainer, which nothing here
# names. One given as an option is used:
#   sh build.sh -c.deb.maintainer="Name <address>"
# Otherwise build.sh takes it from this computer as Debian's own tools do (devscripts' dch):
# DEBFULLNAME and DEBEMAIL (which may itself be "Name <address>"), else the login name and the
# host name.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
command -v uv >/dev/null 2>&1 || { echo "build.sh: uv is needed to build Actuator's wheel: https://docs.astral.sh/uv/" >&2; exit 1; }
command -v npm >/dev/null 2>&1 || { echo "build.sh: npm is needed to install Electron and electron-builder: https://nodejs.org/" >&2; exit 1; }

given=no
for arg in "$@"; do
  case $arg in
    -c.deb.maintainer | -c.deb.maintainer=* | --config.deb.maintainer | --config.deb.maintainer=*) given=yes ;;
  esac
done
if [ "$given" = no ]; then
  name=${DEBFULLNAME:-}
  email=${DEBEMAIL:-}
  case $email in
    *' <'*'>') [ -n "$name" ] || name=${email% <*}; email=${email##* <}; email=${email%>} ;;
  esac
  [ -n "$name" ] || name=$(id -un)
  [ -n "$email" ] || email=$(id -un)@$(uname -n)
  set -- -c.deb.maintainer="$name <$email>" "$@"
fi

(cd "$HERE" && npm ci)
rm -rf "$HERE/core"
mkdir "$HERE/core"
uv build --wheel --out-dir "$HERE/core" "$REPO"
uv export --frozen --project "$REPO" --no-hashes --no-emit-project --all-extras --quiet \
  -o "$HERE/core/constraints.txt"
cp "$REPO/scripts/install.sh" "$HERE/core/install.sh"
WHEEL=$(cd "$HERE/core" && ls actuator-*.whl)
VERSION=$(echo "$WHEEL" | cut -d- -f2)

cd "$HERE"
exec ./node_modules/.bin/electron-builder --publish never -c.extraMetadata.version="$VERSION" "$@"

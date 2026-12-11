#!/usr/bin/env bash
# Build and install the LSEB AprilTag fork into the active Python environment.
#
#   make install-apriltag            (or: bash scripts/install_apriltag.sh)
#
# Environment overrides:
#   APRILTAG_REPO   git URL of the fork (default: the LSEB fork)
#   APRILTAG_REF    branch or tag to build (default: the fork's default branch)
#   PREFIX          install prefix of the C library (default: $CONDA_PREFIX,
#                   else $VIRTUAL_ENV)
#   PYTHON          interpreter to build against (default: $PREFIX/bin/python).
#                   The Python module always goes into this interpreter's
#                   site-packages, whatever PREFIX says.
#   FORCE=1         rebuild even when apriltag already imports
set -euo pipefail

APRILTAG_REPO="${APRILTAG_REPO:-https://github.com/Social-Evolution-and-Behavior/apriltag.git}"
APRILTAG_REF="${APRILTAG_REF:-}"
PREFIX="${PREFIX:-${CONDA_PREFIX:-${VIRTUAL_ENV:-}}}"

die() { echo "install_apriltag: $*" >&2; exit 1; }

[ -n "$PREFIX" ] || die "no environment is active. Activate the yoto env first:
    conda activate yoto"
PYTHON="${PYTHON:-$PREFIX/bin/python}"
[ -x "$PYTHON" ] || die "no Python at $PYTHON"

if [ "${FORCE:-0}" != "1" ] && "$PYTHON" -c "from apriltag import apriltag" 2>/dev/null; then
    echo "apriltag already installed in $PREFIX (FORCE=1 to rebuild)."
    exit 0
fi

missing=()
command -v git >/dev/null || missing+=(git)
command -v cmake >/dev/null || missing+=(cmake)
command -v cc >/dev/null || command -v gcc >/dev/null || missing+=(compiler)
if [ ${#missing[@]} -gt 0 ]; then
    die "missing: ${missing[*]}. Install them with one of:
    sudo apt install build-essential cmake git
    conda install -c conda-forge cmake c-compiler git"
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
echo "Cloning $APRILTAG_REPO ${APRILTAG_REF:+($APRILTAG_REF)}"
git clone --depth 1 ${APRILTAG_REF:+--branch "$APRILTAG_REF"} "$APRILTAG_REPO" "$work/apriltag"

echo "Building against $PYTHON, installing into $PREFIX"
cmake -S "$work/apriltag" -B "$work/apriltag/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DPython3_EXECUTABLE="$PYTHON"
cmake --build "$work/apriltag/build" -j"$(nproc 2>/dev/null || echo 4)"
cmake --install "$work/apriltag/build"

if "$PYTHON" -c "from apriltag import apriltag" 2>/dev/null; then
    echo "apriltag ok"
else
    die "built and installed, but 'from apriltag import apriltag' still fails with $PYTHON"
fi

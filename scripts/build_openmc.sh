#!/usr/bin/env bash
# Build OpenMC with native AetherMC CAD geometry support (zero MOAB, zero DAGMC).
#
# Usage:
#   ./scripts/build_openmc.sh [options]
#
# Options:
#   --jobs N              Parallel build jobs (default: nproc)
#   --build-dir DIR       Out-of-source build root (default: <repo>/build)
#   --install-prefix DIR  Optional CMake install prefix
#   --with-dagmc          Also enable DAGMC alongside AetherMC (default: OFF)
#   --install-python      Install patched OpenMC Python package into active Python
#   --clean               Remove staged OpenMC source and build directories first
#   -h, --help            Show this help message
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

JOBS="$(nproc 2>/dev/null || echo 4)"
BUILD_ROOT="${REPO_ROOT}/build"
INSTALL_PREFIX=""
USE_DAGMC="OFF"
INSTALL_PYTHON="0"
CLEAN="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs|-j)
      JOBS="$2"; shift 2 ;;
    --build-dir)
      BUILD_ROOT="$2"; shift 2 ;;
    --install-prefix)
      INSTALL_PREFIX="$2"; shift 2 ;;
    --with-dagmc)
      USE_DAGMC="ON"; shift ;;
    --install-python)
      INSTALL_PYTHON="1"; shift ;;
    --clean)
      CLEAN="1"; shift ;;
    -h|--help)
      sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1 ;;
  esac
done

SUBMODULE_DIR="${REPO_ROOT}/contrib/openmc"
INTEG_DIR="${REPO_ROOT}/integrations/openmc"
AETHER_BUILD="${BUILD_ROOT}/aethermc"
OMC_SRC_STAGE="${BUILD_ROOT}/openmc_src"
OMC_BUILD="${BUILD_ROOT}/openmc"

if [[ ! -f "${SUBMODULE_DIR}/CMakeLists.txt" ]]; then
  echo "ERROR: OpenMC submodule not initialized at ${SUBMODULE_DIR}." >&2
  echo "Run: git submodule update --init --recursive" >&2
  exit 1
fi

if [[ "${CLEAN}" == "1" ]]; then
  echo "==> Cleaning ${BUILD_ROOT} ..."
  rm -rf "${AETHER_BUILD}" "${OMC_SRC_STAGE}" "${OMC_BUILD}"
fi

# Collect optional prefix paths (e.g., active conda environment for HDF5/fmt/pugixml)
CMAKE_PREFIX_ARGS=()
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  CMAKE_PREFIX_ARGS+=("-DCMAKE_PREFIX_PATH=${CONDA_PREFIX}")
  if [[ -z "${HDF5_ROOT:-}" && -f "${CONDA_PREFIX}/include/hdf5.h" ]]; then
    export HDF5_ROOT="${CONDA_PREFIX}"
  fi
fi

# ------------------------------------------------------------------------------
# 1. Build libaethermc (C++ core + C ABI + pure-HDF5 .h5m / .amc loader)
# ------------------------------------------------------------------------------
echo "==> [1/4] Building libaethermc in ${AETHER_BUILD} ..."
cmake -S "${REPO_ROOT}" -B "${AETHER_BUILD}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DAETHERMC_BUILD_TESTS=OFF \
  -DAETHERMC_ENABLE_HDF5=ON \
  "${CMAKE_PREFIX_ARGS[@]}"
cmake --build "${AETHER_BUILD}" -j "${JOBS}"

AETHER_LIB="${AETHER_BUILD}/libaethermc.so"
if [[ ! -f "${AETHER_LIB}" ]]; then
  AETHER_LIB="$(find "${AETHER_BUILD}" -maxdepth 2 -name 'libaethermc.*' | head -n 1)"
fi
if [[ ! -f "${AETHER_LIB}" ]]; then
  echo "ERROR: Could not locate built libaethermc in ${AETHER_BUILD}" >&2
  exit 1
fi
echo "    Built: ${AETHER_LIB}"

# ------------------------------------------------------------------------------
# 2. Stage clean copy of contrib/openmc + overlay integrations/openmc
# ------------------------------------------------------------------------------
echo "==> [2/4] Staging OpenMC source in ${OMC_SRC_STAGE} (submodule stays clean) ..."
rm -rf "${OMC_SRC_STAGE}"
mkdir -p "${OMC_SRC_STAGE}"
if command -v rsync >/dev/null 2>&1; then
  rsync -a --exclude='.git' "${SUBMODULE_DIR}/" "${OMC_SRC_STAGE}/"
else
  cp -a "${SUBMODULE_DIR}/." "${OMC_SRC_STAGE}/"
  rm -rf "${OMC_SRC_STAGE}/.git"
fi

# Populate .git_archival.txt from submodule git metadata so OpenMC reports exact version
OMC_COMMIT="$(git -C "${SUBMODULE_DIR}" rev-parse HEAD 2>/dev/null || echo 0000000000000000000000000000000000000000)"
OMC_DESCRIBE="$(git -C "${SUBMODULE_DIR}" describe --tags 2>/dev/null || echo v0.16.0-dev)"
cat > "${OMC_SRC_STAGE}/.git_archival.txt" <<EOF
node: ${OMC_COMMIT}
node-short: ${OMC_COMMIT:0:10}
commit: ${OMC_COMMIT}
describe-name: ${OMC_DESCRIBE}
EOF

# Overlay standalone AetherMC integration files
cp -f "${INTEG_DIR}/include/openmc/aether.h" "${OMC_SRC_STAGE}/include/openmc/aether.h"
cp -f "${INTEG_DIR}/include/openmc/aether_mesh.h" "${OMC_SRC_STAGE}/include/openmc/aether_mesh.h"
cp -f "${INTEG_DIR}/src/aether.cpp" "${OMC_SRC_STAGE}/src/aether.cpp"
cp -f "${INTEG_DIR}/src/aether_mesh.cpp" "${OMC_SRC_STAGE}/src/aether_mesh.cpp"
cp -f "${INTEG_DIR}/python/openmc/aether.py" "${OMC_SRC_STAGE}/openmc/aether.py"

# Apply minimal hook patch (zero edits to dagmc.h / dagmc.cpp)
echo "==> [3/4] Applying integrations/openmc/openmc_hooks.patch ..."
patch -p1 -d "${OMC_SRC_STAGE}" -i "${INTEG_DIR}/openmc_hooks.patch"

# ------------------------------------------------------------------------------
# 3. Configure and build OpenMC with -DOPENMC_USE_AETHERMC=ON
# ------------------------------------------------------------------------------
echo "==> [4/4] Building OpenMC (OPENMC_USE_AETHERMC=ON, OPENMC_USE_DAGMC=${USE_DAGMC}) ..."
EXTRA_OMC_ARGS=()
if [[ -n "${INSTALL_PREFIX}" ]]; then
  EXTRA_OMC_ARGS+=("-DCMAKE_INSTALL_PREFIX=${INSTALL_PREFIX}")
fi

# Put build lib/ and libaethermc dir FIRST in RPATH so the local libopenmc.so
# always takes precedence over any preinstalled system/conda libopenmc.so.
BUILD_RPATH="${OMC_BUILD}/lib;${AETHER_BUILD}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  BUILD_RPATH="${BUILD_RPATH};${CONDA_PREFIX}/lib"
fi

cmake -S "${OMC_SRC_STAGE}" -B "${OMC_BUILD}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DOPENMC_USE_OPENMP=ON \
  -DOPENMC_USE_DAGMC="${USE_DAGMC}" \
  -DOPENMC_USE_AETHERMC=ON \
  -DOPENMC_BUILD_TESTS=OFF \
  -DAETHERMC_INCLUDE_DIR="${REPO_ROOT}/include" \
  -DAETHERMC_LIBRARY="${AETHER_LIB}" \
  -DCMAKE_BUILD_RPATH="${BUILD_RPATH}" \
  "${CMAKE_PREFIX_ARGS[@]}" \
  "${EXTRA_OMC_ARGS[@]}"

cmake --build "${OMC_BUILD}" -j "${JOBS}"

if [[ -n "${INSTALL_PREFIX}" ]]; then
  echo "==> Installing OpenMC to ${INSTALL_PREFIX} ..."
  cmake --install "${OMC_BUILD}"
fi

if [[ "${INSTALL_PYTHON}" == "1" ]]; then
  echo "==> Installing patched OpenMC Python package ..."
  python -m pip install --no-build-isolation --no-deps -e "${OMC_SRC_STAGE}"
fi

echo ""
echo "========================================================================"
echo "  OpenMC + AetherMC build complete!"
echo "  Binary:   ${OMC_BUILD}/bin/openmc"
echo "  Library:  ${OMC_BUILD}/lib/libopenmc.so"
echo "  AetherMC: ${AETHER_LIB}"
echo "========================================================================"
"${OMC_BUILD}/bin/openmc" --version

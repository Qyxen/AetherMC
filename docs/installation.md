# Installation

> **Documentation Pages:**
> [Home](index.md) | **Installation** | [Benchmarks](benchmarks.md)

AetherMC has **zero MOAB, zero DAGMC, and zero Embree dependencies**. You can install it as a standalone Python package, build the C++ shared library directly, or build a full OpenMC executable with native AetherMC support.

---

## Prerequisites

| Component | Requirement | Notes |
|---|---|---|
| C++ Compiler | GCC $\ge 9$ or Clang $\ge 11$ (C++17 + OpenMP) | GCC $\ge 12$ recommended for Zen 4 / AVX-512 `-march=native` |
| Build System | CMake $\ge 3.16$ | `make` or `ninja` |
| Python (optional) | Python $\ge 3.9$, `numpy`, `h5py` | Required for `pip install` and `.stl` / `.h5m` Python tools |
| HDF5 C Library (optional) | `libhdf5` (serial or parallel) | Required only for native C++ `.h5m` loading and OpenMC builds |

---

## 1. Clone the Repository

Clone with `--recursive` if you also plan to build OpenMC from the pinned `contrib/openmc` submodule:

```bash
git clone --recursive https://github.com/approx-infinity/AetherMC.git
cd AetherMC
```

If you already cloned without `--recursive`, initialize the submodule later with:

```bash
git submodule update --init --recursive
```

---

## 2. Standalone Python Package (`aethermc`)

Install AetherMC in editable (or regular) mode into your active Python / Conda environment:

```bash
pip install -e .
```

This compiles the native shared library (`_libaethermc`) with OpenMP and native SIMD optimizations and installs the `aethermc` package (`.h5m`, `.stl`, and `.amc` loaders + batch ray tracing).

Verify the installation:

```bash
python -c "import aethermc; print(aethermc.__version__)"
python -m unittest discover -s tests -p "test_python_api.py" -v
```

---

## 3. Standalone C++ Library (`libaethermc`)

To build the C++17 library and C ABI (`include/aethermc/aethermc_c.h`) standalone via CMake:

```bash
cmake -S . -B build_lib -DCMAKE_BUILD_TYPE=Release
cmake --build build_lib -j
ctest --test-dir build_lib --output-on-failure
```

CMake automatically detects the HDF5 C library to enable direct C++ `.h5m` loading (`-DAETHERMC_ENABLE_HDF5=ON` by default). To build a completely dependency-free core (supporting flat arrays and `.amc` only), pass `-DAETHERMC_ENABLE_HDF5=OFF`.

---

## 4. OpenMC with Native AetherMC Support (Zero MOAB / Zero DAGMC)

AetherMC bundles a one-command build script (`scripts/build_openmc.sh`) that:

1. Compiles `libaethermc.so` (with pure-HDF5 `.h5m` and `.amc` support) into `build/aethermc/`.
2. Copies the pinned upstream OpenMC submodule (`contrib/openmc`) into `build/openmc_src/` (keeping the submodule clean).
3. Overlays `integrations/openmc/` (`GeometryType::AETHER`, `AetherUniverse`, `AetherCell`, `AetherSurface`, `openmc.AetherUniverse`) and applies `openmc_hooks.patch`.
4. Builds OpenMC in `build/openmc/` with `-DOPENMC_USE_AETHERMC=ON -DOPENMC_USE_DAGMC=OFF`.

### Build Command

```bash
./scripts/build_openmc.sh --jobs $(nproc)
```

If your HDF5, `fmt`, or `pugixml` packages live inside a Conda environment, activate that environment (so `$CONDA_PREFIX` is set) before running the script. To select a specific compiler (for example, system GCC for AVX-512 support):

```bash
CC=/usr/bin/gcc CXX=/usr/bin/g++ ./scripts/build_openmc.sh --jobs $(nproc)
```

### Build Script Options

| Option | Description |
|---|---|
| `--jobs N` / `-j N` | Number of parallel compilation jobs (default: `nproc`). |
| `--build-dir DIR` | Custom out-of-source build directory (default: `<repo>/build`). |
| `--install-prefix DIR` | Run `cmake --install` into `DIR` after building. |
| `--install-python` | Install the patched OpenMC Python package (including `openmc.AetherUniverse`) into the active Python environment. |
| `--with-dagmc` | Also enable DAGMC alongside AetherMC (disabled by default). |
| `--clean` | Remove staged OpenMC source and build directories before rebuilding. |

### Verify the Build

```bash
./build/openmc/bin/openmc --version
```

Confirm the feature summary reports:

```text
DAGMC support:         no
AetherMC support:      yes
```

Verify dynamic linkage contains `libaethermc.so` and **no** MOAB, DAGMC, or Embree libraries:

```bash
ldd ./build/openmc/bin/openmc | grep -iE 'aether|moab|dagmc|embree|dd'
```

Run the end-to-end OpenMC integration test suite (requires `OPENMC_CROSS_SECTIONS` pointing to your nuclear data `cross_sections.xml`):

```bash
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
  python tests/test_openmc_integration.py
```

---

## Troubleshooting

- **HDF5 not found during CMake configure**: export `HDF5_ROOT=/path/to/hdf5` (or activate the Conda environment containing `hdf5`).
- **`contrib/openmc` directory is empty**: run `git submodule update --init --recursive` from the repository root.
- **Wrong `libopenmc.so` picked up at runtime**: `scripts/build_openmc.sh` automatically prepends `build/openmc/lib` and `build/aethermc` to the binary RPATH so it takes precedence over any preinstalled system or Conda `libopenmc.so`.

# Installation

AetherMC has **zero MOAB, zero DAGMC, zero Embree, and zero libMesh dependencies**. You can install it as a standalone Python package, build the C++ shared library directly, or compile a full OpenMC executable with native AetherMC CAD geometry and unstructured tetrahedral mesh tally (`AetherMesh`) support.

## Prerequisites

| Component | Requirement | Notes |
|---|---|---|
| C++ Compiler | GCC $\ge 9$ or Clang $\ge 11$ (C++17 + OpenMP) | GCC $\ge 12$ recommended for Zen 4 / AVX-512 `-march=native` |
| Build System | CMake $\ge 3.16$ | `make` or `ninja` |
| Python *(optional)* | Python $\ge 3.9$, `numpy`, `h5py` | Required for `pip install` and `.stl` / `.h5m` Python tools |
| HDF5 C Library *(optional)* | `libhdf5` (serial or parallel) | Required only for native C++ `.h5m` loading and OpenMC builds |

---

## 1. Clone the Repository

Clone with `--recursive` if you plan to build OpenMC from the pinned `contrib/openmc` submodule:

```bash
git clone --recursive https://github.com/Qyxen/AetherMC.git
cd AetherMC
```

!!! tip "Already cloned without `--recursive`?"
    Initialize the OpenMC submodule at any time with:
    ```bash
    git submodule update --init --recursive
    ```

---

## 2. Choose Your Installation Mode

=== "Python Package (pip)"

    Install AetherMC in editable (or regular) mode into your active Python or Conda environment:

    ```bash
    pip install -e .
    ```

    This compiles the native shared library (`_libaethermc`) with OpenMP and native SIMD optimizations and installs the `aethermc` package (`.h5m`, `.stl`, and `.amc` loaders plus batch ray tracing).

    Verify the installation:

    ```bash
    python -c "import aethermc; print(aethermc.__version__)"
    python -m unittest discover -s tests -p "test_python_api.py" -v
    ```

=== "C++ Library (CMake)"

    Build the C++17 shared library and C ABI (`include/aethermc/aethermc_c.h`) standalone:

    ```bash
    cmake -S . -B build_lib -DCMAKE_BUILD_TYPE=Release
    cmake --build build_lib -j
    ctest --test-dir build_lib --output-on-failure
    ```

    CMake automatically detects the HDF5 C library to enable direct C++ `.h5m` loading (`-DAETHERMC_ENABLE_HDF5=ON` by default). For a completely dependency-free build (flat arrays and `.amc` only), pass `-DAETHERMC_ENABLE_HDF5=OFF`.

=== "OpenMC + AetherMC (Zero-MOAB)"

    Run the bundled one-command build script:

    ```bash
    ./scripts/build_openmc.sh --jobs $(nproc)
    ```

    If your HDF5, `fmt`, or `pugixml` packages live in a Conda environment, activate that environment first (so `$CONDA_PREFIX` is set). To select a specific compiler (e.g., system GCC for AVX-512):

    ```bash
    CC=/usr/bin/gcc CXX=/usr/bin/g++ ./scripts/build_openmc.sh --jobs $(nproc)
    ```

---

## 3. OpenMC Build Details & Verification

`scripts/build_openmc.sh` performs a clean out-of-source build without modifying the `contrib/openmc` submodule:

1. Compiles `libaethermc.so` (with pure-HDF5 `.h5m` and `.amc` support) into `build/aethermc/`.
2. Copies `contrib/openmc` into `build/openmc_src/`.
3. Overlays `integrations/openmc/` (`GeometryType::AETHER`, `AetherUniverse`, `AetherCell`, `AetherSurface`, `AetherMesh`, `openmc.AetherMCUniverse`) and applies `openmc_hooks.patch`.
4. Builds OpenMC in `build/openmc/` with `-DOPENMC_USE_AETHERMC=ON -DOPENMC_USE_DAGMC=OFF -DOPENMC_USE_LIBMESH=OFF`.

### Build Script Options

| Option | Description |
|---|---|
| `--jobs N` / `-j N` | Number of parallel compilation jobs (default: `nproc`). |
| `--build-dir DIR` | Custom out-of-source build directory (default: `<repo>/build`). |
| `--install-prefix DIR` | Run `cmake --install` into `DIR` after building. |
| `--install-python` | Install the patched OpenMC Python package (including `openmc.AetherMCUniverse`) into the active Python environment. |
| `--with-dagmc` | Also enable DAGMC alongside AetherMC (disabled by default). |
| `--clean` | Remove staged OpenMC source and build directories before rebuilding. |

### Verify Binary & Zero-MOAB Linkage

```bash
./build/openmc/bin/openmc --version
```

Confirm the feature summary reports:

```text
DAGMC support:         no
AetherMC support:      yes
XDG support:           no
libMesh support:       no
```

!!! tip "Runtime Analytic Distillation Toggle"
    `AetherMC` runs in **strict faceted parity mode by default** (`enable_analytic_surfaces = false`) so faceted CAD geometries — such as hexagonal reactor ducts — preserve exact polyhedral volume. To opt into `Aether-ASD` analytic surface distillation on smooth CAD curves, export `AETHERMC_ANALYTIC=1` before running OpenMC or pass `aethermc.Config(enable_analytic_surfaces=True)` in Python.

Verify dynamic linkage contains `libaethermc.so` and **no** MOAB, DAGMC, or Embree libraries:

```bash
ldd ./build/openmc/bin/openmc | grep -iE 'aether|moab|dagmc|embree|dd'
```

Run the end-to-end OpenMC integration test suite:

```bash
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
  python tests/test_openmc_integration.py
```

---

## Troubleshooting

??? question "HDF5 not found during CMake configure"
    Export `HDF5_ROOT=/path/to/hdf5` or activate the Conda environment containing `hdf5` before running CMake or `./scripts/build_openmc.sh`.

??? question "`contrib/openmc` directory is empty"
    Run `git submodule update --init --recursive` from the repository root.

??? question "Wrong `libopenmc.so` loaded at runtime"
    `scripts/build_openmc.sh` automatically prepends `build/openmc/lib` and `build/aethermc` to the executable RPATH so locally built libraries take precedence over any preinstalled system or Conda `libopenmc.so`.

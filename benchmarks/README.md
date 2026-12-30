# Reproducing the AetherMC Benchmarks

This folder contains all scripts required to reproduce every table in [`docs/benchmarks.md`](../docs/benchmarks.md).

## One-Command Turnkey Scripts (Requires Conda / Miniconda / Anaconda)

Pick one of the two automated scripts below — both auto-detect Conda, create isolated environments, build everything out-of-source, and run the benchmarks:

### Option A — AetherMC & AetherMesh Only (1 Zero-MOAB Env)

Creates a single clean `aethermc` Conda environment (**zero MOAB, zero DAGMC, zero Embree, zero XDG, zero libMesh**), builds zero-MOAB OpenMC, and runs all AetherMC & AetherMesh benchmarks:

```bash
OPENMC_CROSS_SECTIONS=/path/to/endfb-viii.0-hdf5/cross_sections.xml \
  ./benchmarks/run_aethermc_only.sh
```

### Option B — Full 4-Way Comparison (AetherMC + MOAB DAGMC + Double-Down + XDG)

Sets up both the clean zero-MOAB `aethermc` env and an isolated `openmc-baselines` env, builds MOAB DAGMC, Double-Down (Embree 4), and XDG (Embree 4) out-of-source in `build/baselines/`, generates `bench_models/*.h5m`, and reproduces **every single table in `docs/benchmarks.md` (Sections 1–4)**:

```bash
OPENMC_CROSS_SECTIONS=/path/to/endfb-viii.0-hdf5/cross_sections.xml \
  ./benchmarks/run_all_baselines.sh
```

*(Both scripts support `--threads N`, `--jobs N`, `--xs PATH`, `--skip-setup`, and `--help`.)*

---

## Environments at a Glance

A common question is: **do I need one Conda environment or multiple?**

| Goal | Environments Needed | External Libraries Needed |
|---|---|---|
| **Run AetherMC & AetherMesh benchmarks** (Sections 1–4, AetherMC columns) | **1 single environment** (`aethermc`) | **None** (zero MOAB, zero DAGMC, zero Embree, zero XDG, zero libMesh) |
| **Also run side-by-side baselines** (MOAB DAGMC, Double-Down, XDG 0.14.1 columns) | **1 extra optional baseline environment** (`openmc-baselines`) to hold the compiled MOAB/Embree/XDG OpenMC binaries | MOAB, DAGMC, Intel Embree 4, Double-Down, XDG |

> **Why separate binaries for baselines?** OpenMC selects its geometry/mesh engines at compile time (`OPENMC_USE_AETHERMC`, `OPENMC_USE_DAGMC`, `OPENMC_USE_XDG`). Keeping baseline binaries in a separate environment or prefix keeps your `aethermc` environment 100% MOAB-free. You still run every Python benchmark script from **`conda activate aethermc`** and simply pass `--openmc-moab`, `--openmc-dd`, or `--openmc-xdg` pointing to any baseline OpenMC binaries you want to compare against.

---

## Files in `benchmarks/`

| File | Reproduces |
|---|---|
| `run_aethermc_only.sh` | **One-command runner (AetherMC & AetherMesh only)** — creates 1 zero-MOAB Conda env, builds OpenMC + AetherMC, and runs all standalone benchmarks. |
| `run_all_baselines.sh` | **One-command runner (All 4 engines)** — builds AetherMC + MOAB DAGMC + Double-Down (Embree 4) + XDG (Embree 4), generates `bench_models/*.h5m`, and runs Sections 1–4 side-by-side. |
| `gen_cad_models.cpp` | Generates the 3 benchmark reactor `.h5m` files (`pwr_assembly.h5m`, `tokamak_blanket.h5m`, `pebble_bed.h5m`) into `bench_models/`. |
| `run_raw_raytracing.cpp` | **Section 1** — Raw 1T & multi-thread CAD ray-tracing speed, build time, RAM, and zero-miss check (AetherMC standalone, plus optional `-DAETHERMC_BENCH_XDG` side-by-side XDG comparison). |
| `bench_and_verify.cpp` | **Section 1** — Ray-for-ray cross-check and raw speed comparison against MOAB DAGMC and Double-Down (Embree 4). |
| `run_openmc_benchmarks.py` | **Section 2** — Full ENDF/B-VIII.0 OpenMC transport on the 3 reactor models (AetherMC standalone or side-by-side vs. MOAB DAGMC & Double-Down). |
| `run_tetmesh_benchmarks.py` | **Section 4** — Unstructured tetrahedral mesh tallies on programmatic 6k / 24.5k / 82.9k tet meshes (`AetherMesh` standalone or side-by-side vs. MOAB & XDG). |

*(Section 3, Pure `.stl` → `.amc` vs. Analytic CSG, is reproduced by `tests/test_openmc_integration.py`.)*

---

## Part 1 — Setup (Single Zero-MOAB Environment)

### 1. Clone AetherMC (with pinned OpenMC submodule)

```bash
git clone --recursive https://github.com/Qyxen/AetherMC.git
cd AetherMC
```

### 2. Create the `aethermc` Conda environment

```bash
conda create -y -n aethermc -c conda-forge \
  python=3.12 numpy h5py scipy matplotlib \
  cmake hdf5 fmt pugixml libpng zlib
conda activate aethermc
```

### 3. Install AetherMC and build zero-MOAB OpenMC

```bash
pip install --no-build-isolation --no-deps -e .
./scripts/build_openmc.sh --install-python --jobs $(nproc)
```

Verify the built OpenMC binary reports `AetherMC support: yes` and `DAGMC support: no`:

```bash
./build/openmc/bin/openmc --version
```

### 4. Point `OPENMC_CROSS_SECTIONS` to ENDF/B-VIII.0 nuclear data

Download the official OpenMC ENDF/B-VIII.0 HDF5 library from [openmc.org/official-data-libraries](https://openmc.org/official-data-libraries/), extract it, and export:

```bash
export OPENMC_CROSS_SECTIONS=/path/to/endfb-viii.0-hdf5/cross_sections.xml
```

---

## Part 2 — Run Zero-MOAB AetherMC Benchmarks (No External Models Needed)

Sections 3 and 4 generate all geometry and tetrahedral meshes automatically — no external CAD files or MOAB installation required:

### Section 3 — Pure `.stl` → `.amc` vs. Analytic CSG

```bash
python tests/test_openmc_integration.py --threads $(nproc)
```

### Section 4 — Unstructured Tetrahedral Mesh Tallies (`AetherMesh`)

Generates 6,000 ($10^3 \times 6$), 24,576 ($16^3 \times 6$), and 82,944 ($24^3 \times 6$) Tet4 meshes via `aethermc.TetMesh.from_box()` and scores track-length & collision `flux` + `fission`:

```bash
python benchmarks/run_tetmesh_benchmarks.py --threads $(nproc)
```

---

## Part 3 — Run the 3-Reactor `.h5m` Benchmarks (Sections 1 & 2)

### 1. Generate the 3 reactor `.h5m` models (`bench_models/`)

The 3 benchmark reactor `.h5m` models (`pwr_assembly.h5m`, `tokamak_blanket.h5m`, `pebble_bed.h5m`) are written in standard DAGMC MOAB `.h5m` format so the exact same files can be loaded by MOAB DAGMC, Double-Down, XDG, and AetherMC. Generating them once requires `moab` (e.g., from a separate `conda create -n moab-tools -c conda-forge moab eigen` environment):

```bash
# Run once using any environment that has MOAB headers/libraries ($MOAB_PREFIX)
g++ -O3 -std=c++17 \
  -I"$MOAB_PREFIX/include" -I"$MOAB_PREFIX/include/eigen3" \
  benchmarks/gen_cad_models.cpp \
  -L"$MOAB_PREFIX/lib" -lMOAB -Wl,-rpath,"$MOAB_PREFIX/lib" \
  -o build/gen_cad_models

./build/gen_cad_models bench_models
```

Once `bench_models/*.h5m` exist, switch back to `conda activate aethermc` (zero MOAB needed to run AetherMC).

### 2. Section 1 — Raw CAD Ray Tracing (AetherMC Standalone)

```bash
g++ -O3 -std=c++17 -march=native -fopenmp -Iinclude \
  benchmarks/run_raw_raytracing.cpp \
  -Lbuild/aethermc -laethermc -Wl,-rpath,"$PWD/build/aethermc" \
  -o build/run_raw_raytracing

./build/run_raw_raytracing bench_models/pwr_assembly.h5m 1.5
./build/run_raw_raytracing bench_models/tokamak_blanket.h5m 12.0
./build/run_raw_raytracing bench_models/pebble_bed.h5m 8.0
```

### 3. Section 2 — Full 3-Reactor ENDF/B-VIII.0 OpenMC Transport

```bash
python benchmarks/run_openmc_benchmarks.py --threads $(nproc)
```

---

## Part 4 — Optional Side-by-Side Comparisons (MOAB DAGMC, Double-Down, XDG)

If you also want to reproduce the **MOAB DAGMC**, **Double-Down (Embree 4)**, and **XDG (Embree 4)** baseline columns side-by-side:

### 1. Build or install the optional baseline binaries (in a separate environment/prefix)

1. **MOAB DAGMC + MOAB `UnstructuredMesh` OpenMC:**
   ```bash
   conda create -y -n openmc-moab -c conda-forge openmc dagmc moab
   # Binary is at: $CONDA_PREFIX_MOAB/bin/openmc
   ```
2. **Double-Down (Intel Embree 4) OpenMC:**
   Build [Intel Embree 4](https://github.com/RenderKit/embree), [double-down](https://github.com/pshriwise/double-down), [DAGMC](https://github.com/svalinn/DAGMC) with `-DDOUBLE_DOWN=ON`, and OpenMC with `-DOPENMC_USE_DAGMC=ON` pointing to that DAGMC prefix.
3. **XDG (Intel Embree 4 + MOAB) OpenMC:**
   Build [XDG](https://github.com/xdg-org/xdg) with `-DXDG_ENABLE_MOAB=ON -DXDG_ENABLE_EMBREE=ON` into `$XDG_PREFIX`, then build OpenMC with `-DOPENMC_USE_XDG=ON -DXDG_DIR=$XDG_PREFIX/lib/cmake/xdg`.

### 2. Run side-by-side comparisons (from your `aethermc` environment)

- **Section 1 — Raw CAD Ray Tracing vs. XDG (Embree 4 + MOAB):**
  ```bash
  g++ -O3 -std=c++17 -march=native -fopenmp \
    -DAETHERMC_BENCH_XDG -DXDG_EMBREE4 -DXDG_ENABLE_EMBREE -DXDG_ENABLE_MOAB \
    -Iinclude -I"$XDG_PREFIX/include" -I"$EMBREE_PREFIX/include" \
    -I"$MOAB_PREFIX/include" -I"$MOAB_PREFIX/include/eigen3" \
    benchmarks/run_raw_raytracing.cpp \
    -Lbuild/aethermc -laethermc -L"$XDG_PREFIX/lib" -lxdg \
    -L"$EMBREE_PREFIX/lib" -lembree4 -L"$MOAB_PREFIX/lib" -lMOAB \
    -Wl,-rpath,"$PWD/build/aethermc:$XDG_PREFIX/lib:$EMBREE_PREFIX/lib:$MOAB_PREFIX/lib" \
    -o build/run_raw_raytracing_xdg

  ./build/run_raw_raytracing_xdg bench_models/pwr_assembly.h5m 1.5
  ./build/run_raw_raytracing_xdg bench_models/tokamak_blanket.h5m 12.0
  ./build/run_raw_raytracing_xdg bench_models/pebble_bed.h5m 8.0
  ```

- **Section 2 — 3-Reactor OpenMC Transport vs. MOAB DAGMC & Double-Down:**
  ```bash
  conda activate aethermc
  python benchmarks/run_openmc_benchmarks.py \
    --openmc-aether ./build/openmc/bin/openmc \
    --openmc-moab /path/to/openmc_moab \
    --openmc-dd /path/to/openmc_double_down \
    --threads $(nproc)
  ```

- **Section 4 — Unstructured TetMesh Tallies vs. MOAB & XDG:**
  ```bash
  conda activate aethermc
  python benchmarks/run_tetmesh_benchmarks.py \
    --openmc-aether ./build/openmc/bin/openmc \
    --openmc-moab /path/to/openmc_moab \
    --openmc-xdg /path/to/openmc_xdg \
    --threads $(nproc)
  ```

# AetherMC Reproducible Benchmarks

This directory contains all scripts needed to reproduce every table in [`docs/benchmarks.md`](../docs/benchmarks.md).

## Files

| File | Reproduces |
|---|---|
| `gen_cad_models.cpp` | Generates the 3 benchmark `.h5m` reactor models (`pwr_assembly.h5m`, `tokamak_blanket.h5m`, `pebble_bed.h5m`) into `bench_models/` (requires MOAB). |
| `run_raw_raytracing.cpp` | **Section 1** — Raw 1T & multi-thread finite-MFP / `INF` ray-tracing throughput, build time, RAM, and zero-miss check (zero MOAB). |
| `bench_and_verify.cpp` | **Section 1** — Ray-for-ray cross-check and raw speed comparison against MOAB DAGMC and Double-Down (Embree 4.4). |
| `run_openmc_benchmarks.py` | **Section 2** — Full continuous-energy ENDF/B-VIII.0 OpenMC transport on the 3 reactor models (AetherMC, optional MOAB DAGMC & Double-Down). |
| `run_tetmesh_benchmarks.py` | **Section 4** — Unstructured tetrahedral mesh tallies (`AetherMesh` vs. optional MOAB & XDG 0.14.1) on programmatic 6k / 24.5k / 82.9k tet meshes. |

*(Section 3, Pure `.stl` → `.amc` vs. Analytic CSG, is reproduced directly by `tests/test_openmc_integration.py`.)*

---

## Quick Start

### 1. Build OpenMC + AetherMC (Zero-MOAB)

```bash
./scripts/build_openmc.sh --jobs $(nproc)
```

### 2. Section 1 — Raw CAD Ray Tracing

```bash
g++ -O3 -std=c++17 -march=native -fopenmp -Iinclude \
  benchmarks/run_raw_raytracing.cpp \
  -Lbuild/aethermc -laethermc -Wl,-rpath,$PWD/build/aethermc \
  -o build/run_raw_raytracing

./build/run_raw_raytracing bench_models/pwr_assembly.h5m 1.5
./build/run_raw_raytracing bench_models/tokamak_blanket.h5m 12.0
./build/run_raw_raytracing bench_models/pebble_bed.h5m 8.0
```

### 3. Section 2 — 3-Reactor OpenMC Transport (ENDF/B-VIII.0)

```bash
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
  python benchmarks/run_openmc_benchmarks.py --threads $(nproc)
```

Optional side-by-side comparison against MOAB DAGMC and Double-Down:

```bash
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
  python benchmarks/run_openmc_benchmarks.py \
    --openmc-aether ./build/openmc/bin/openmc \
    --openmc-moab /path/to/openmc_moab \
    --openmc-dd /path/to/openmc_double_down \
    --threads $(nproc)
```

### 4. Section 3 — Pure `.stl` → `.amc` vs. Analytic CSG

```bash
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
  python tests/test_openmc_integration.py --threads $(nproc)
```

### 5. Section 4 — Unstructured Tetrahedral Mesh Tallies (`AetherMesh` vs. MOAB & XDG)

```bash
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
  python benchmarks/run_tetmesh_benchmarks.py \
    --openmc-aether ./build/openmc/bin/openmc \
    --threads $(nproc)
```

With optional MOAB and XDG baselines:

```bash
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
  python benchmarks/run_tetmesh_benchmarks.py \
    --openmc-aether ./build/openmc/bin/openmc \
    --openmc-moab /path/to/openmc_moab \
    --openmc-xdg /path/to/openmc_xdg \
    --threads $(nproc)
```

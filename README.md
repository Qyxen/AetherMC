# AetherMC

[![CI](https://github.com/Qyxen/AetherMC/actions/workflows/ci.yml/badge.svg)](https://github.com/Qyxen/AetherMC/actions/workflows/ci.yml)
[![Docs](https://github.com/Qyxen/AetherMC/actions/workflows/docs.yml/badge.svg)](https://qyxen.github.io/AetherMC/)

**AetherMC** (*Adaptive Exact Topological Hierarchy with Explicit Radii*) is a standalone, zero-MOAB, zero-DAGMC, watertight CAD geometry engine designed for high-performance Monte Carlo neutron and photon transport (including native OpenMC integration).

**Documentation:** [Online Docs](https://qyxen.github.io/AetherMC/) · [Home](docs/index.md) · [Installation](docs/installation.md) · [Examples](docs/examples/index.md) · [Benchmarks](docs/benchmarks.md)

It natively loads **`.h5m`** (via pure HDF5 — **no MOAB, DAGMC, or Embree required**), **binary/ASCII `.stl`** CAD assemblies (with automatic vertex welding and conformal shared-face stitching), and compact **`.amc`** binary containers.

---

## Key Innovations

1. **Single-Pass AVX-512 FP64 Watertight Woop-8 + Cache-Aligned BVH8**:
   - Parallel binned-SAH binary BVH collapsed to an 8-wide BVH8 with strictly conservative FP32 slab bounds (`std::nextafter` + Ize 2013 slack) and branchless `popcnt == 1/2` traversal.
   - Pre-oriented outward FP64 SoA leaf packets (`TriPack8`, 8 triangles/packet) evaluated simultaneously in AVX-512 (`__m512d`) with branchless backface culling, zero divisions during range screening, and strictly non-contracted IEEE-754 edge cross-products (`fp-contract=off`) guaranteeing **0 cracks on shared edges and vertices**.
2. **Physics–Geometry Co-Design (Collision-First Bounded Transport + Anisotropic CSDF + Inscribed Primitives)**:
   - Combines per-volume exact inscribed safe spheres/Z-cylinders with a per-volume-gated anisotropic $64^3$ Conservative Signed-Distance Field (CSDF) grid.
   - Short-circuits interior collisions in **~3 ns (zero `sqrt()`, zero BVH traversal)** whenever $\|\mathbf{r} - \mathbf{c}\|^2 < (D_{\text{safe}} - d_{\text{coll}})^2$ while keeping **100% exact surface tracking** (exact track-length tallies, void streaming, and bit-for-bit PRNG equivalence).
3. **Automatic Exact Convex-Polytope Fast Path**:
   - Automatically detects strictly convex CAD volumes ($\le 24$ planes) and evaluates exit distances via a division-free AVX-512 FP64 half-space solver (`PlanePack8`).
4. **Pre-Compiled Flat Topology & $O(1)$ Global `find_volume()`**:
   - Bakes `surf_idx`, `next_vol_idx`, and unit normals directly into leaf packets; accelerates global volume lookup via $O(1)$ CSDF + single-ray Global BVH8.
5. **Zero MOAB / Zero DAGMC / Zero Embree**:
   - Pure C++17 + OpenMP + AVX-512/AVX2/portable SIMD + optional HDF5 C library for direct `.h5m` loading.

---

## Installation (Standalone Python & C++)

```bash
git clone --recursive https://github.com/Qyxen/AetherMC.git
cd AetherMC
pip install -e .
```

Optional standalone C++ shared library build via CMake:

```bash
cmake -S . -B build_lib
cmake --build build_lib -j
ctest --test-dir build_lib --output-on-failure
```

---

## Building OpenMC with Native AetherMC Support (Zero MOAB / Zero DAGMC)

AetherMC pins official upstream OpenMC as a clean Git submodule at `contrib/openmc` and keeps all integration files (`GeometryType::AETHER`, `AetherUniverse`, `AetherCell`, `AetherSurface`, `openmc.AetherMCUniverse`, and a minimal hook patch) self-contained under `integrations/openmc/`.

Build an AetherMC-enabled OpenMC binary with **zero MOAB, zero DAGMC, and zero Embree**:

```bash
git submodule update --init --recursive
./scripts/build_openmc.sh --jobs $(nproc)
```

Verify the resulting binary:

```bash
./build/openmc/bin/openmc --version
# DAGMC support:         no
# AetherMC support:      yes

ldd ./build/openmc/bin/openmc | grep -iE 'aether|moab|dagmc|embree'
# libaethermc.so => .../build/aethermc/libaethermc.so
```

Optional flags for `./scripts/build_openmc.sh`:
- `--install-prefix /path/to/prefix` — install OpenMC into a custom prefix.
- `--install-python` — install the patched OpenMC Python API (with `openmc.AetherMCUniverse`) into the active Python environment.
- `--with-dagmc` — optionally enable DAGMC alongside AetherMC (disabled by default).

### Using `openmc.AetherMCUniverse` in OpenMC (`.h5m` or `.stl` → `.amc`)

Load an existing `.h5m` CAD file directly in OpenMC with zero MOAB/DAGMC (drop-in syntax matching `openmc.DAGMCUniverse`):

```python
import openmc

univ = openmc.AetherMCUniverse("tokamak_blanket.h5m")
openmc.Geometry(univ).export_to_xml()
```

Or assemble multi-part `.stl` files in Python, export a compact `.amc` binary, and run directly in zero-MOAB OpenMC:

```python
import openmc
import aethermc

eng = aethermc.from_stl(
    {"uo2": "fuel.stl", "zircaloy": "clad.stl", "water": "moderator.stl"},
    length_multiplier=0.1,  # e.g., mm -> cm
    auto_orient=True,
    auto_graveyard=True,
)
eng.export_amc("assembly.amc")

univ = openmc.AetherMCUniverse("assembly.amc")
openmc.Geometry(univ).export_to_xml()
```

---

## Quick Start (Standalone Python Ray-Tracing)

```python
import aethermc

eng = aethermc.load("tokamak_blanket.h5m")  # supports .h5m, .amc, .stl
print(eng.stats())

vol = eng.find_volume([620.0, 0.0, 0.0])
hit = eng.ray_fire(vol, [620.0, 0.0, 0.0], [1.0, 0.0, 0.0])
print(f"dist={hit.dist:.6f} cm, surf={hit.surf_idx}, next_vol={hit.next_vol_idx}")

# OpenMP-parallel batch ray-fire (100M+ rays/s)
dists, surfs, next_vols, tri_ids = eng.ray_fire_batch(vol_ids, origins, directions, max_dists)
```

---

## Repository Layout

```text
AetherMC/
├── include/aethermc/          # C++17 core & C ABI headers (aethermc.hpp, aethermc_c.h)
├── src/                       # Core engine, C ABI, pure-HDF5 .h5m & .amc I/O
├── python/aethermc/           # Standalone pip-installable Python package (.h5m, .stl, .amc)
├── contrib/openmc/            # Pinned upstream OpenMC Git submodule (unmodified)
├── integrations/openmc/       # Standalone OpenMC GeometryType::AETHER integration & hooks patch
├── scripts/build_openmc.sh    # One-command zero-MOAB OpenMC + AetherMC builder
└── tests/                     # C++, Python API, benchmark, and OpenMC integration tests
```

---

## Verified Benchmark Results

Hardware: AMD Ryzen 7 8745H (8C/16T Zen 4, AVX-512), GCC 15.2, OpenMC 0.16.0 continuous-energy ENDF/B-VIII.0, Intel Embree 4.4.0.

### Raw Ray-Tracing Throughput & Exactness

* **150,000 random rays** vs. Double-Down (Embree 4.4): `0` missed rays, `0` surface mismatches, `0` CSDF errors, max relative distance error $2.8 \times 10^{-13}$ – $6.2 \times 10^{-12}$.
* **60,000 vertex- and edge-aimed watertightness torture rays**: `0 / 60,000` misses.

| CAD Model | MOAB DAGMC (1T) | Double-Down Embree 4.4 (1T) | AetherMC Full (1T) | Speedup vs DAGMC / vs DD | 16T: DD vs AetherMC |
|---|---:|---:|---:|---:|---:|
| **PWR 7×7 Assembly** (35k tris, 102 vols) | 2,862 ns/ray | 256.3 ns/ray | **121.6 ns/ray** | **23.5× / 2.11×** | 30.0 → **86.9 Mray/s (2.90×)** |
| **ITER D-Torus Tokamak** (102k tris, non-convex) | 4,690 ns/ray | 636.7 ns/ray | **76.4 ns/ray** | **61.4× / 8.33×** | 23.5 → **140.7 Mray/s (6.00×)** |
| **Pebble-Bed HTGR** (177k tris, 216 spheres) | 2,872 ns/ray | 343.8 ns/ray | **77.1 ns/ray** | **37.2× / 4.46×** | 35.3 → **172.2 Mray/s (4.87×)** |

### Full End-to-End OpenMC Continuous-Energy ENDF/B-VIII.0 Simulations (16 Threads)

| OpenMC Simulation | MOAB DAGMC | Double-Down (Embree 4.4) | AetherMC (Zero-MOAB) | Speedup (vs DAGMC / vs DD) | Physics Check (0 lost) |
|---|---:|---:|---:|---:|---|
| **ITER D-Torus Tokamak** (14.1 MeV D-T, TBR) | 4,793 p/s | 51,154 p/s | **95,516 p/s** | **19.93× / 1.87×** | TBR = `0.68144 ± 0.00216` (exact match) |
| **Pebble-Bed HTGR** (Eigenvalue $k_{\text{eff}}$) | 18,374 p/s | 152,011 p/s | **280,521 p/s** | **15.27× / 1.85×** | $k_{\text{eff}}$ = `0.47414 ± 0.00158` (exact match) |
| **PWR 7×7 Assembly** (Eigenvalue $k_{\text{eff}}$) | 67,045 p/s | 264,928 p/s | **419,341 p/s** | **6.25× / 1.58×** | $k_{\text{eff}}$ = `0.15426 ± 0.00066` (exact match) |
| *Native Analytic OpenMC CSG Reference (PWR 7×7)* | — | — | *411,606 p/s* | *AetherMC = **1.02×** of CSG* | $k_{\text{eff}}$ = `0.15283 ± 0.00102` |
| **OpenMC Reflective Test** (`refl/dagmc.h5m`) | — | 168,050 p/s | **317,386 p/s** | **— / 1.89×** | $k_{\text{eff}}$ = `1.39454 ± 0.00225` (0 lost) |

---

## Running Tests

```bash
# Standalone Python API tests (.h5m, .stl, .amc, watertightness)
python -m unittest discover -s tests -p "test_python_api.py" -v

# End-to-end zero-MOAB OpenMC integration tests (requires ./scripts/build_openmc.sh)
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml python tests/test_openmc_integration.py
```

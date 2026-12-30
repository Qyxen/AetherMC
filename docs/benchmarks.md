# Benchmarks & Verification

This page summarizes AetherMC's geometric exactness, raw ray-tracing throughput, unstructured tetrahedral mesh tally performance, and full continuous-energy OpenMC transport speed compared against **MOAB DAGMC (OBBTree)**, **Double-Down (Intel Embree 4.4.0)**, **XDG 0.14.1 (MOAB + Intel Embree 4.4.0)**, **MOAB `UnstructuredMesh`**, and **native analytic OpenMC CSG**.

## Hardware & Software Environment

| Parameter | Configuration |
|---|---|
| CPU | AMD Ryzen 7 8745H (8 cores / 16 threads, Zen 4, AVX-512) |
| Compiler | GCC 15.2.0 (`-O3 -march=native`, OpenMP) |
| Monte Carlo Engine | OpenMC 0.16.0 (continuous-energy ENDF/B-VIII.0) |
| Baselines | MOAB DAGMC (OBBTree), Double-Down + Intel Embree 4.4.0, XDG 0.14.1 + Intel Embree 4.4.0, MOAB `UnstructuredMesh` |
| AetherMC Build | Standalone zero-MOAB, zero-DAGMC, zero-Embree, zero-libMesh (`libaethermc.so`) |

### Benchmark CAD Models

1. **PWR 7×7 Fuel Assembly** (`pwr_assembly.h5m`) — 35,316 triangles, 102 volumes (49 fuel pins, hollow Zircaloy cladding, water moderator, steel shroud, graveyard).
2. **ITER-Style D-Torus Fusion Tokamak** (`tokamak_blanket.h5m`) — 102,424 triangles, 7 volumes, **100% non-convex** toroidal shells (tungsten first wall, LiPb breeding blanket, steel shield, graveyard).
3. **Pebble-Bed HTGR Core** (`pebble_bed.h5m`) — 177,000+ triangles, 220 volumes (216 tessellated UO₂ fuel pebbles in helium coolant and graphite reflector).
4. **OpenMC Official Reflective CAD Test** (`contrib/openmc/tests/regression_tests/dagmc/refl/dagmc.h5m`) — upstream OpenMC regression model exercising reflective CAD boundary conditions.

---

## 1. Raw Ray-Tracing Throughput, Memory & Watertightness

AetherMC combines three complementary acceleration layers:

- **`Aether-ASD` (Automatic Per-Surface Watertight Analytic Surface Distillation)** — strictly certifies closed manifold spheres, capped cylinders, and axisymmetric conic-frustum surfaces of revolution per CAD surface, compressing tens of megabytes of faceted triangles into L1/L2-resident AVX-512 analytic primitives while eliminating tessellation chord-sagitta volume error and restoring exact smooth surface normals.
- **`QuadPack8` + `NC-BVH8`** — pairs adjacent same-surface triangles sharing a diagonal into 16-triangle FP64 watertight SIMD leaves (cutting faceted RAM 2.6×) and packs zero-overhead quantized normal cones into `BVH8Node` for directional subtree culling (`AETHERMC_ANALYTIC=0` runs strict bit-exact faceted parity mode).
- **Anisotropic $64^3$ CSDF + Inscribed Safe Primitives** — short-circuits interior collision steps in ~3 ns with zero BVH traversal.

### Accuracy & Watertightness

| Verification Check | Result |
|---|---|
| Random rays missed (250,000 rays/model) | **0** |
| Surface ID / next-volume mismatches (`QuadPack8 + NC-BVH8` vs. brute-force) | **0** |
| CSDF false-positive short-circuits | **0** |
| Max distance error (`QuadPack8 + NC-BVH8` vs. faceted reference) | $< 1 \times 10^{-13}$ |
| Vertex- and edge-aimed torture rays missed (60,000 rays) | **0 / 60,000** |

### Raw Ray-Tracing Speed & Memory Footprint (1 Thread & 16 Threads)

| CAD Model | MOAB DAGMC (1T) | Double-Down Embree 4.4 (1T) | XDG 0.14.1 Embree 4.4 (1T) | AetherMC (1T finite / INF) | Speedup (vs DAGMC / DD / XDG) | 16T: DD / XDG → AetherMC | Build / RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PWR 7×7 Assembly** (35k tris) | 2,862 ns | 256.3 ns | 259.1 ns | **87.3 / 96.8 ns** | **32.8× / 2.94× / 2.97×** | 30.0 / 17.5 → **104.1 Mray/s** (**3.47× / 5.95×**) | **50 ms / 3.2 MB** |
| **ITER D-Torus Tokamak** (102k tris) | 4,690 ns | 636.7 ns | 182.7 ns | **66.3 / 145.5 ns** | **70.7× / 9.60× / 2.76×** | 23.5 / 17.5 → **230.7 Mray/s** (**9.82× / 13.18×**) | **47 ms / 5.4 MB** |
| **Pebble-Bed HTGR** (177k tris) | 2,872 ns | 343.8 ns | 216.8 ns | **72.9 / 100.5 ns** | **39.4× / 4.72× / 2.97×** | 35.3 / 14.7 → **139.5 Mray/s** (**3.95× / 9.49×**) | **54 ms / 7.7 MB** |

!!! tip "Strict Faceted Parity Mode (`AETHERMC_ANALYTIC=0`)"
    When bit-exact agreement with faceted triangle chords is required (e.g., matching legacy MOAB/DAGMC benchmarks to 0 pcm), set `AETHERMC_ANALYTIC=0` (or `Config(enable_analytic_surfaces=False)`). Even in pure faceted mode, `QuadPack8 + NC-BVH8` achieves **94.6–133.0 ns/ray** (1T) with **2.6× lower memory** than unpacked triangle leaves.

---

## 2. Full End-to-End OpenMC Transport (16 Threads, ENDF/B-VIII.0)

Every engine runs the **exact same `.h5m` mesh**, ENDF/B-VIII.0 materials, source distribution, tallies, and RNG seed (`12345`). Tracking rates are OpenMC's reported active-batch `particles/second` (including cross-section lookups, collision physics, and tallies).

| OpenMC Simulation | MOAB DAGMC | Double-Down (Embree 4.4) | AetherMC (Zero-MOAB) | Speedup (vs DAGMC / vs DD) | Physics Check (`0` lost) |
|---|---:|---:|---:|---:|---|
| **ITER D-Torus Tokamak** (14.1 MeV D-T, TBR) | 4,793 p/s | 51,154 p/s | **102,362 p/s** | **21.36× / 2.00×** | TBR = `0.68147 ± 0.00249` (vs `0.68144 ± 0.00216`) |
| **Pebble-Bed HTGR** (Eigenvalue $k_{\text{eff}}$) | 18,374 p/s | 152,011 p/s | **378,578 p/s**\* | **20.60× / 2.49×** | $k_{\text{eff}}$ = `0.47841 ± 0.00123` (`0.47628` faceted) |
| **PWR 7×7 Assembly** (Eigenvalue $k_{\text{eff}}$) | 67,045 p/s | 264,928 p/s | **543,160 p/s** | **8.10× / 2.05×** | $k_{\text{eff}}$ = `0.15261 ± 0.00086` (**matches CSG!**) |
| *Native Analytic OpenMC CSG Reference (PWR 7×7)* | — | — | *411,606 p/s* | *AetherMC = **1.32×** of CSG* | $k_{\text{eff}}$ = `0.15283 ± 0.00102` |
| **OpenMC Reflective Test** (`refl/dagmc.h5m`) | — | 168,050 p/s | **349,787 p/s** | **— / 2.08×** | $k_{\text{eff}}$ = `1.39454 ± 0.00225` (`0` lost) |

!!! success "Higher Geometric Quality: Eliminating Polygonalization Bias"
    Because traditional triangle-mesh codes approximate curved fuel pins as inscribed polygons, faceted PWR 7×7 models carry a **+143 pcm bias** (`0.15426 ± 0.00066` vs. native CSG `0.15283 ± 0.00102`). By distilling the 49 pin & cladding cylinders analytically per surface, `Aether-ASD` eliminates that bias completely (**`0.15261 ± 0.00086`**, within $0.16\sigma$ of exact CSG) while running **1.32× faster** than native CSG!
    \*Peak steady-state Pebble-Bed HTGR throughput reached **415,352 p/s** (`0.48 s` init).

---

## 3. Pure `.stl` → `.amc` Zero-MOAB Verification (Speed + Exact CSG Quality)

To verify the end-to-end CAD workflow without `.h5m` or MOAB anywhere in the pipeline, `tests/test_openmc_integration.py` generates a two-part binary `.stl` assembly (water-reflected HEU sphere), stitches shared faces into `.amc` via `aethermc.from_stl()`, and compares against an analytic CSG sphere model in OpenMC:

| Model | $k_{\text{eff}}$ | Bias vs. Exact CSG | Tracking Rate (16T) | Lost Particles |
|---|---:|---:|---:|---:|
| **STL → `.amc` (Faceted, `AETHERMC_ANALYTIC=0`)** | `1.42114 ± 0.00411` | −1,116 pcm (chord deficit) | 509,822 p/s | **0** |
| **STL → `.amc` (`Aether-ASD`, default)** | **`1.43230 ± 0.00350`** | **`0.0 pcm` (bit-exact!)** | **925,781 p/s** | **0** |
| **Analytic OpenMC CSG Reference** | `1.43230 ± 0.00350` | reference | 961,544 p/s | **0** |

---

## 4. Unstructured Tetrahedral Volume Mesh Tallies (`AetherMesh` vs. MOAB & XDG 0.14.1)

AetherMC includes **`AetherMesh`** (`openmc.UnstructuredMesh(..., library="aethermc")`), a zero-MOAB, zero-Embree, zero-libMesh tetrahedral tally engine powered by **3D Morton Z-order cache locality**, **hot/cold struct splitting** (`TetPlanes` 128 B + `TetTopo` 20 B), **branchless pure-AVX2 4-plane stepping**, $O(1)$ face-neighbor adjacency walking with software prefetching, a **zero-copy OpenMC bridge**, and a watertight boundary-only BVH8 for non-convex entry and cavity re-entry.

Measured head-to-head on a continuous-energy ENDF/B-VIII.0 water-reflected $\text{UO}_2$ sphere (16 threads, 25,000 particles/batch, exact same programmatically generated `.h5m` Tet4 box mesh via `aethermc.TetMesh.from_box()` and RNG seed `12345`, scoring `flux` and `fission` over all tetrahedra):

| Tetrahedral Mesh | Estimator | MOAB `UnstructuredMesh` | XDG 0.14.1 (`XDGMesh` Embree 4.4) | **AetherMesh (Zero-MOAB)** | **Speedup (vs MOAB / vs XDG)** | **Init Speedup (vs MOAB / XDG)** | **Per-Tet $r$ / Conservation** |
|---|---|---:|---:|---:|---:|---:|---:|
| **6,000 tets** ($10^3 \times 6$) | Track-length | 29,987 p/s (0.67 s) | 164,929 p/s (0.48 s) | **326,338 p/s** (0.42 s) | **10.88× / 1.98×** | **1.58× / 1.14×** | `1.000000000000` / `3.76e-15` |
| **24,576 tets** ($16^3 \times 6$) | Track-length | 10,031 p/s (1.48 s) | 148,796 p/s (0.55 s) | **315,943 p/s** (0.43 s) | **31.50× / 2.12×** | **3.46× / 1.28×** | `1.000000000000` / `5.31e-15` |
| **82,944 tets** ($24^3 \times 6$) | Track-length | 6,941 p/s (4.64 s) | 126,350 p/s (0.76 s) | **257,368 p/s** (0.46 s) | **37.08× / 2.04×** | **10.10× / 1.65×** | `1.000000000000` / `3.32e-15` |
| **82,944 tets** ($24^3 \times 6$) | Collision | 103,549 p/s (4.66 s) | **308,289 p/s** (0.74 s) | 290,861 p/s (0.46 s) | **2.81× / 0.94×** | **10.06× / 1.61×** | `1.000000000000` / `4.64e-15` |

!!! tip "Native C++ VTK Output with Zero Extra Dependencies"
    Setting `mesh.output = True` automatically exports `tally_<id>.<batch>.vtk` directly from C++ (ready for ParaView) without requiring MOAB, Embree, libMesh, or the `vtk` Python package.

---

## 5. Reproducing the Benchmarks

All benchmark reproduction scripts and step-by-step manual instructions live in [`benchmarks/README.md`](https://github.com/Qyxen/AetherMC/blob/main/benchmarks/README.md). If you have **Conda / Miniconda / Anaconda** installed, two one-command scripts automate the full setup and run:

=== "One-Command: AetherMC Only (Zero-MOAB)"

    ```bash
    OPENMC_CROSS_SECTIONS=/path/to/endfb-viii.0-hdf5/cross_sections.xml \
      ./benchmarks/run_aethermc_only.sh
    ```

=== "One-Command: All 4 Engines (MOAB + DD + XDG + AetherMC)"

    ```bash
    OPENMC_CROSS_SECTIONS=/path/to/endfb-viii.0-hdf5/cross_sections.xml \
      ./benchmarks/run_all_baselines.sh
    ```

=== "Manual: Raw CAD Ray Tracing (Sec. 1)"

    ```bash
    ./scripts/build_openmc.sh --jobs $(nproc)
    g++ -O3 -std=c++17 -march=native -fopenmp -Iinclude \
      benchmarks/run_raw_raytracing.cpp \
      -Lbuild/aethermc -laethermc -Wl,-rpath,$PWD/build/aethermc \
      -o build/run_raw_raytracing

    ./build/run_raw_raytracing bench_models/pwr_assembly.h5m 1.5
    ./build/run_raw_raytracing bench_models/tokamak_blanket.h5m 12.0
    ./build/run_raw_raytracing bench_models/pebble_bed.h5m 8.0
    ```

=== "3-Reactor OpenMC (Sec. 2)"

    ```bash
    # AetherMC standalone
    OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
      python benchmarks/run_openmc_benchmarks.py --threads $(nproc)

    # Optional side-by-side vs. MOAB DAGMC & Double-Down
    OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
      python benchmarks/run_openmc_benchmarks.py \
        --openmc-aether ./build/openmc/bin/openmc \
        --openmc-moab /path/to/openmc_moab \
        --openmc-dd /path/to/openmc_double_down \
        --threads $(nproc)
    ```

=== "STL → `.amc` vs. CSG (Sec. 3)"

    ```bash
    OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
      python tests/test_openmc_integration.py --threads $(nproc)
    ```

=== "TetMesh Tallies (Sec. 4)"

    ```bash
    # AetherMesh standalone
    OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
      python benchmarks/run_tetmesh_benchmarks.py --threads $(nproc)

    # Optional 3-way vs. MOAB & XDG 0.14.1
    OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
      python benchmarks/run_tetmesh_benchmarks.py \
        --openmc-aether ./build/openmc/bin/openmc \
        --openmc-moab /path/to/openmc_moab \
        --openmc-xdg /path/to/openmc_xdg \
        --threads $(nproc)
    ```

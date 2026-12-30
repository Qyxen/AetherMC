# Benchmarks & Verification

This page summarizes AetherMC's geometric exactness, raw ray-tracing throughput, and full continuous-energy OpenMC transport performance compared against **MOAB DAGMC (OBBTree)**, **Double-Down (Intel Embree 4.4.0)**, and **native analytic OpenMC CSG**.

## Hardware & Software Environment

| Parameter | Configuration |
|---|---|
| CPU | AMD Ryzen 7 8745H (8 cores / 16 threads, Zen 4, AVX-512) |
| Compiler | GCC 15.2.0 (`-O3 -march=native`, OpenMP) |
| Monte Carlo Engine | OpenMC 0.16.0 (continuous-energy ENDF/B-VIII.0) |
| Baselines | MOAB DAGMC (OBBTree) and Double-Down + Intel Embree 4.4.0 |
| AetherMC Build | Standalone zero-MOAB, zero-DAGMC, zero-Embree (`libaethermc.so`) |

### Benchmark CAD Models

1. **PWR 7×7 Fuel Assembly** (`pwr_assembly.h5m`) — 35,316 triangles, 102 volumes (49 fuel pins, hollow Zircaloy cladding, water moderator, steel shroud, graveyard).
2. **ITER-Style D-Torus Fusion Tokamak** (`tokamak_blanket.h5m`) — 102,424 triangles, 7 volumes, **100% non-convex** toroidal shells (tungsten first wall, LiPb breeding blanket, steel shield, graveyard).
3. **Pebble-Bed HTGR Core** (`pebble_bed.h5m`) — 177,000+ triangles, 220 volumes (216 tessellated UO₂ fuel pebbles in helium coolant and graphite reflector).
4. **OpenMC Official Reflective CAD Test** (`contrib/openmc/tests/regression_tests/dagmc/refl/dagmc.h5m`) — upstream OpenMC regression model exercising reflective CAD boundary conditions.

---

## 1. Raw Ray-Tracing Throughput & Watertightness

Measured across **150,000 random interior rays** (cross-checked ray-for-ray against Double-Down / Embree 4.4) plus **60,000 adversarial rays aimed directly at shared triangle vertices and edges**.

### Accuracy & Watertightness

| Verification Check | Result |
|---|---|
| Random rays missed (150,000 rays) | **0** |
| Surface ID / next-volume mismatches | **0** |
| CSDF false-positive short-circuits | **0** |
| Max relative distance error vs. Embree 4.4 | $2.8 \times 10^{-13}$ – $6.2 \times 10^{-12}$ |
| Vertex- and edge-aimed torture rays missed (60,000 rays) | **0 / 60,000** |

### Raw Ray-Tracing Speed (1 Thread & 16 Threads)

| CAD Model | MOAB DAGMC (1T) | Double-Down Embree 4.4 (1T) | AetherMC Full (1T) | Speedup (vs DAGMC / vs DD) | 16T: DD → AetherMC |
|---|---:|---:|---:|---:|---:|
| **PWR 7×7 Assembly** (35k tris) | 2,862 ns/ray | 256.3 ns/ray | **121.6 ns/ray** | **23.5× / 2.11×** | 30.0 → **86.9 Mray/s (2.90×)** |
| **ITER D-Torus Tokamak** (102k tris) | 4,690 ns/ray | 636.7 ns/ray | **76.4 ns/ray** | **61.4× / 8.33×** | 23.5 → **140.7 Mray/s (6.00×)** |
| **Pebble-Bed HTGR** (177k tris) | 2,872 ns/ray | 343.8 ns/ray | **77.1 ns/ray** | **37.2× / 4.46×** | 35.3 → **172.2 Mray/s (4.87×)** |

!!! note "CSDF Short-Circuit Rate"
    On finite collision steps, AetherMC's anisotropic $64^3$ CSDF + inscribed primitives short-circuit **69.7%** of rays on the ITER D-Torus Tokamak and **54.6%** of rays on the Pebble-Bed HTGR in ~3 ns with zero BVH traversal.

---

## 2. Full End-to-End OpenMC Transport (16 Threads, ENDF/B-VIII.0)

Every engine runs the **exact same `.h5m` mesh**, ENDF/B-VIII.0 materials, source distribution, tallies, and RNG seed (`12345`). Tracking rates are OpenMC's reported active-batch `particles/second` (including cross-section lookups, collision physics, and tallies).

| OpenMC Simulation | MOAB DAGMC | Double-Down (Embree 4.4) | AetherMC (Zero-MOAB) | Speedup (vs DAGMC / vs DD) | Physics Check (`0` lost) |
|---|---:|---:|---:|---:|---|
| **ITER D-Torus Tokamak** (14.1 MeV D-T, TBR) | 4,793 p/s | 51,154 p/s | **95,516 p/s** | **19.93× / 1.87×** | TBR = `0.68144 ± 0.00216` (exact match) |
| **Pebble-Bed HTGR** (Eigenvalue $k_{\text{eff}}$) | 18,374 p/s | 152,011 p/s | **280,521 p/s** | **15.27× / 1.85×** | $k_{\text{eff}}$ = `0.47414 ± 0.00158` (exact match) |
| **PWR 7×7 Assembly** (Eigenvalue $k_{\text{eff}}$) | 67,045 p/s | 264,928 p/s | **419,341 p/s**\* | **6.25× / 1.58×** | $k_{\text{eff}}$ = `0.15426 ± 0.00066` (exact match) |
| *Native Analytic OpenMC CSG Reference (PWR 7×7)* | — | — | *411,606 p/s* | *AetherMC $\ge$ **1.02×** of CSG* | $k_{\text{eff}}$ = `0.15283 ± 0.00102` |
| **OpenMC Reflective Test** (`refl/dagmc.h5m`) | — | 168,050 p/s | **317,386 p/s** | **— / 1.89×** | $k_{\text{eff}}$ = `1.39454 ± 0.00225` (`0` lost) |

!!! info "Standalone Zero-MOAB PWR Speed"
    \*On the standalone zero-MOAB `GeometryType::AETHER` binary (eliminating DAGMC wrapper dispatch completely), PWR 7×7 further reached **527,111 p/s** ($k_{\text{eff}}$ = `0.15426 ± 0.00066`, `0` lost).

---

## 3. Pure `.stl` → `.amc` Zero-MOAB Verification

To verify the end-to-end CAD workflow without `.h5m` or MOAB anywhere in the pipeline, `tests/test_openmc_integration.py` generates a two-part binary `.stl` assembly (water-reflected HEU sphere), stitches shared faces into `.amc` via `aethermc.from_stl()`, and compares against an analytic CSG sphere model in OpenMC:

| Model | $k_{\text{eff}}$ | Tracking Rate (16T) | Lost Particles |
|---|---:|---:|---:|
| **STL → `.amc` → OpenMC (`<aether_universe>`)** | `1.42114 ± 0.00411` | 509,822 p/s | **0** |
| **Analytic OpenMC CSG Reference** | `1.43230 ± 0.00350` | 1,035,280 p/s | **0** |

*(The ~0.7% $k_{\text{eff}}$ offset corresponds directly to the finite-tessellation volume ratio of a subdivision-3 icosphere relative to an exact sphere.)*

---

## 4. Unstructured Tetrahedral Volume Mesh Tallies (`AetherMesh` vs. MOAB)

AetherMC includes **`AetherMesh`** (`openmc.UnstructuredMesh(..., library="aethermc")`), a zero-MOAB, zero-libMesh tetrahedral tally engine powered by cache-aligned 4-plane AVX2 convex stepping, $O(1)$ face-neighbor adjacency walking, a thread-local start hint cache, and a compact watertight boundary-only BVH8 for non-convex entry and cavity re-entry.

Measured on a continuous-energy ENDF/B-VIII.0 water-reflected $\text{UO}_2$ sphere (16 threads, 25,000 particles/batch, exact same `.h5m` Tet4 mesh and RNG seed, scoring `flux` and `fission` over all tetrahedra):

| Tetrahedral Mesh | Estimator | MOAB `UnstructuredMesh` | **AetherMesh (Zero-MOAB)** | **Active Speedup** | **Init Speedup** | **Per-Tet Pearson $r$** | **Sum vs. Cell Tally** |
|---|---|---:|---:|---:|---:|---:|---:|
| **6,000 tets** ($10^3 \times 6$) | Track-length | 13,576 p/s (0.74 s init) | **164,711 p/s** (0.50 s init) | **12.13×** | **1.49×** | `1.000000000000` | `6.73e-15` |
| **24,576 tets** ($16^3 \times 6$) | Track-length | 4,503 p/s (1.64 s init) | **198,207 p/s** (0.49 s init) | **44.02×** | **3.32×** | `1.000000000000` | `1.17e-14` |
| **82,944 tets** ($24^3 \times 6$) | Track-length | 3,755 p/s (4.72 s init) | **164,233 p/s** (0.53 s init) | **43.73×** | **8.88×** | `1.000000000000` | `5.31e-15` |
| **82,944 tets** ($24^3 \times 6$) | Collision | 31,296 p/s | **195,484 p/s** | **6.25×** | **8.88×** | `1.000000000000` | exact |
| *Bare OpenMC baseline (no mesh tally)* | — | — | *267,640 p/s* | *61–73% of bare speed* | — | — | — |

!!! tip "Native C++ VTK Output with Zero Extra Dependencies"
    Setting `mesh.output = True` automatically exports `tally_<id>.<batch>.vtk` directly from C++ (ready for ParaView) without requiring MOAB, libMesh, or the `vtk` Python package.

---

## 5. Reproducing the Benchmarks

=== "Integration & Physics Suite"

    ```bash
    ./scripts/build_openmc.sh --jobs $(nproc)
    OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
      python tests/test_openmc_integration.py --threads $(nproc)
    ```

=== "3-Reactor Benchmark (AetherMC)"

    ```bash
    OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
      python tests/run_openmc_benchmarks.py --threads $(nproc)
    ```

=== "Side-by-Side Comparison (Optional)"

    ```bash
    OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
      python tests/run_openmc_benchmarks.py \
        --openmc-aether ./build/openmc/bin/openmc \
        --openmc-moab /path/to/openmc_moab \
        --openmc-dd /path/to/openmc_double_down \
        --threads $(nproc)
    ```

# AetherMC

**AetherMC** (*Adaptive Exact Topological Hierarchy with Explicit Radii*) is a standalone, zero-MOAB, zero-DAGMC, zero-libMesh watertight CAD geometry and unstructured tetrahedral mesh tally engine built for high-performance Monte Carlo neutron and photon transport.

The full benchmark methodology and latest results are maintained in the separate [benchmark_AetherMC project](https://github.com/Qyxen/benchmark_AetherMC/blob/main/docs/benchmarks.md).

<div class="grid cards" markdown>

-   :material-lightning-bolt:{ .lg .middle } **Up to 67× Faster Ray Tracing (44.3× Faceted)**

    ---

    `QuadPack8` + `NC-BVH8` + `~3 ns` CSDF delivers up to **44.3×** speedup over MOAB in strict faceted mode (**4.00×** vs. XDG on W7-X stellarator), and up to **67.0×** (`1T`) / **172×** (`16T`) with opt-in `Aether-ASD` (**3.26×** faster than native CSG on PWR 7×7).

-   :material-shield-check:{ .lg .middle } **Zero Cracks & Strict Validation**

    ---

    Strictly non-contracted FP64 shared-diagonal `QuadPack8` (`fp-contract=off`, **0 / 80,000** edge/vertex torture misses, **0 / 800,000** Embree 4 parity mismatches), strict `.h5m`/`.amc` validation, and zero chord-sagitta bias under `Aether-ASD`.

-   :material-cube-outline:{ .lg .middle } **Up to 38.1× Faster Unstructured Tet Mesh Tallies**

    ---

    `AetherMesh` scores flux and reaction rates over 3D tetrahedral meshes via Morton Z-order locality, branchless AVX2 4-plane stepping, and native `.vtk` export — **up to 3.95× faster than XDG 0.14.1**.

-   :material-atom:{ .lg .middle } **Native Zero-MOAB OpenMC Integration**

    ---

    First-class `openmc.AetherMCUniverse` (`GeometryType::AETHER`) and `openmc.UnstructuredMesh(..., library="aethermc")` built cleanly against a pinned upstream OpenMC submodule.

</div>

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Inputs["CAD & Mesh Inputs (Zero MOAB / DAGMC / libMesh)"]
        H5M[".h5m (Pure HDF5)"]
        STL[".stl Assembly (Binary / ASCII)"]
        AMC[".amc CAD Container"]
        TET[".amsh / .vtk / .h5m Tet4 Mesh"]
    end

    subgraph Engine["libaethermc (C++17 + OpenMP + AVX-512 / AVX2)"]
        CSDF["Anisotropic 64³ CSDF +<br/>Inscribed Spheres / Cylinders"]
        ASD["Aether-ASD Per-Surface<br/>Analytic Distillation (Opt-In)"]
        CONV["Convex Polytope Solver<br/>(AVX-512 PlanePack8, ≤ 48 planes)"]
        BVH["NC-BVH8 + Watertight FP64<br/>16-Tri QuadPack8 Leaves"]
        TMESH["AetherMesh (Morton Z-Order +<br/>AVX2 4-Plane Tet Stepping)"]
    end

    subgraph Frontends["Interfaces"]
        PY["Python API (pip install aethermc)"]
        CABI["C ABI (aethermc_c.h / tetmesh_c.h)"]
        OMC["OpenMC Native Integration<br/>(AetherMCUniverse & AetherMesh)"]
    end

    H5M --> Engine
    STL --> PY --> AMC --> Engine
    H5M --> PY
    TET --> Engine
    Engine --> PY
    Engine --> CABI --> OMC
```

---

## Core Technical Pillars

1. **`QuadPack8` + `NC-BVH8` Watertight Faceted Engine (Default Mode)**
   Pairs adjacent same-surface triangles sharing a diagonal into 16-triangle FP64 SoA quads (`QuadPack8`, `960 B` vs. `1,408 B`, `-ffp-contract=off` shared-edge antisymmetry) inside an 8-wide conservative BVH8 that packs quantized two-normal cones into unused padding bytes (**0 extra bytes**) for directional subtree culling.
2. **`Aether-ASD` — Opt-In Per-Surface Analytic Distillation (`AETHERMC_ANALYTIC=1`)**
   Disabled by default so faceted CAD ducts (e.g., VVER hex assemblies) remain polyhedral. When opted in, centered Gauss-Newton + $3\times 3$ Jacobi fitting, tightened 1.5% area/volume parity gates, PR #11 sagitta-clearance overlap checks, and iterative seam-closure co-certification distill spheres, arbitrary-axis/split-sector cylinders (`GCYL`), circular/annular caps (`DISK`), and Z-axisymmetric revolutions (`FRUSTUM`) with **0 cracks** and up to **6.7× lower peak RSS** than Double-Down.
3. **Physics–Geometry Co-Design (Collision-First Bounded Transport)**
   Combines per-volume exact inscribed safe spheres/Z-cylinders with a per-volume-gated anisotropic $64^3$ Conservative Signed-Distance Field (CSDF). Whenever a sampled collision distance satisfies $\|\mathbf{r} - \mathbf{c}\|^2 < (D_{\text{safe}} - d_{\text{coll}})^2$, ray tracing short-circuits in **~3 ns** (zero `sqrt()`, zero BVH traversal) with **100% exact surface tracking**.
4. **Automatic Convex-Polytope Fast Path**
   Strictly convex CAD volumes ($\le 48$ unique planes) are automatically compiled into division-free AVX-512 FP64 half-space packets (`PlanePack8`).
5. **`AetherMesh` — Unstructured Tetrahedral Volume Mesh Tallies**
   Reorders hot stepping structures along a 30-bit 3D Morton Z-order curve (keeping external bin IDs strictly invariant), steps across tetrahedra via branchless AVX2 4-plane exit solving + $O(1)$ face-neighbor adjacency + software prefetching, and bridges directly into OpenMC with zero staging copies and native C++ `.vtk` export.

---

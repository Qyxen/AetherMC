# AetherMC

**AetherMC** (*Adaptive Exact Topological Hierarchy with Explicit Radii*) is a standalone, zero-MOAB, zero-DAGMC, zero-libMesh watertight CAD geometry and unstructured tetrahedral mesh tally engine built for high-performance Monte Carlo neutron and photon transport.

The full benchmark methodology and latest results are maintained in the separate [benchmark_AetherMC project](https://github.com/Qyxen/benchmark_AetherMC/blob/main/docs/benchmarks.md).

<div class="grid cards" markdown>

-   :material-lightning-bolt:{ .lg .middle } **Up to 70.7× Faster Ray Tracing**

    ---

    L1-resident `Aether-ASD` analytic distillation + `QuadPack8` & `NC-BVH8` + ~3 ns CSDF collision short-circuiting — up to **1.32× faster than native CSG** in OpenMC.

-   :material-shield-check:{ .lg .middle } **Zero Cracks & Zero Polygonalization Bias**

    ---

    Strictly non-contracted FP64 shared-diagonal `QuadPack8` (`fp-contract=off`, **0 / 60,000** misses) plus exact analytic volume & smooth normals (`0.0 pcm` vs. CSG).

-   :material-cube-outline:{ .lg .middle } **37× Faster Unstructured Tet Mesh Tallies**

    ---

    `AetherMesh` scores flux and reaction rates over 3D tetrahedral meshes via Morton Z-order locality, branchless AVX2 4-plane stepping, and native `.vtk` export.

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
        ASD["Aether-ASD Per-Surface<br/>Analytic Distillation (L1 BVH8)"]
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

1. **`Aether-ASD` — Per-Surface Watertight Analytic Surface Distillation**
   Runs a strict 4-condition topological & geometric certification per CAD surface (zero boundary edges, tight vertex residual, area parity, consistent outward normal sign) to distill closed spheres, capped cylinders, and axisymmetric conic-frustum surfaces of revolution into L1/L2-resident AVX-512 analytic BVH8 trees. Adjacent volumes share identical analytic equations (**zero cracks**), memory shrinks up to **16.9×**, and polygonal chord-sagitta volume bias vanishes (`AETHERMC_ANALYTIC=0` restores strict faceted parity).
2. **`QuadPack8` + `NC-BVH8` Watertight Faceted Engine**
   Pairs adjacent same-surface triangles sharing a diagonal into 16-triangle FP64 SoA quads (`QuadPack8`, **2.6×** smaller RAM, non-contracted `fp-contract=off` shared-edge antisymmetry) inside an 8-wide conservative BVH8 that packs quantized normal cones into unused padding bytes (**0 extra bytes**) for directional subtree culling.
3. **Physics–Geometry Co-Design (Collision-First Bounded Transport)**
   Combines per-volume exact inscribed safe spheres/Z-cylinders with a per-volume-gated anisotropic $64^3$ Conservative Signed-Distance Field (CSDF). Whenever a sampled collision distance satisfies $\|\mathbf{r} - \mathbf{c}\|^2 < (D_{\text{safe}} - d_{\text{coll}})^2$, ray tracing short-circuits in **~3 ns** (zero `sqrt()`, zero BVH traversal) with **100% exact surface tracking**.
4. **Automatic Convex-Polytope Fast Path**
   Strictly convex CAD volumes ($\le 48$ unique planes) are automatically compiled into division-free AVX-512 FP64 half-space packets (`PlanePack8`).
5. **`AetherMesh` — Unstructured Tetrahedral Volume Mesh Tallies**
   Reorders hot stepping structures along a 30-bit 3D Morton Z-order curve (keeping external bin IDs strictly invariant), steps across tetrahedra via branchless AVX2 4-plane exit solving + $O(1)$ face-neighbor adjacency + software prefetching, and bridges directly into OpenMC with zero staging copies and native C++ `.vtk` export.

---

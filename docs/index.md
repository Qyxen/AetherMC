# AetherMC

**AetherMC** (*Adaptive Exact Topological Hierarchy with Explicit Radii*) is a standalone, zero-MOAB, zero-DAGMC, watertight CAD geometry engine built for high-performance Monte Carlo neutron and photon transport.

<div class="grid cards" markdown>

-   :material-lightning-bolt:{ .lg .middle } **Up to 61× Faster Ray Tracing**

    ---

    Single-pass AVX-512 FP64 watertight Woop-8 leaf packets + cache-aligned BVH8 + ~3 ns CSDF collision short-circuiting.

-   :material-shield-check:{ .lg .middle } **Zero Cracks, Zero Lost Particles**

    ---

    Strictly non-contracted IEEE-754 edge cross-products (`fp-contract=off`) verified with **0 / 60,000** edge/vertex misses and **0** lost OpenMC particles.

-   :material-package-variant-closed:{ .lg .middle } **Zero MOAB, DAGMC, or Embree**

    ---

    Pure C++17 + OpenMP engine loading `.h5m` (pure HDF5), binary/ASCII `.stl` assemblies, and compact `.amc` containers directly.

-   :material-atom:{ .lg .middle } **Native OpenMC Integration**

    ---

    First-class `GeometryType::AETHER` (`<aether_universe>`) built cleanly against a pinned upstream OpenMC submodule.

</div>

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Inputs["CAD Inputs (Zero MOAB / DAGMC)"]
        H5M[".h5m (Pure HDF5)"]
        STL[".stl Assembly (Binary / ASCII)"]
        AMC[".amc Binary Container"]
    end

    subgraph Engine["libaethermc (C++17 + OpenMP + AVX-512)"]
        CSDF["Anisotropic 64³ CSDF +<br/>Inscribed Spheres / Cylinders"]
        CONV["Convex Polytope Solver<br/>(Division-Free AVX-512 PlanePack8)"]
        BVH["Cache-Aligned BVH8 +<br/>Watertight FP64 Woop-8 (TriPack8)"]
        TOPO["Pre-Compiled Flat Topology +<br/>O(1) Global find_volume()"]
    end

    subgraph Frontends["Interfaces"]
        PY["Python API (pip install aethermc)"]
        CABI["C ABI (aethermc_c.h)"]
        OMC["OpenMC Native Integration<br/>(GeometryType::AETHER)"]
    end

    H5M --> Engine
    STL --> PY --> AMC --> Engine
    H5M --> PY
    Engine --> PY
    Engine --> CABI --> OMC
```

---

## Core Technical Pillars

1. **Watertight AVX-512 FP64 Woop-8 + Conservative BVH8**
   Parallel binned-SAH binary BVH collapsed to an 8-wide BVH8 with strictly conservative FP32 slab bounds (`std::nextafter` + Ize 2013 slack) and specialized branchless `popcnt == 1/2` traversal. Pre-oriented outward FP64 SoA leaf packets (`TriPack8`, 8 triangles/packet) are evaluated simultaneously with strictly non-contracted IEEE-754 edge cross-products (`fp-contract=off`), guaranteeing **0 cracks on shared edges and vertices**.
2. **Physics–Geometry Co-Design (Collision-First Bounded Transport)**
   Combines per-volume exact inscribed safe spheres/Z-cylinders with a per-volume-gated anisotropic $64^3$ Conservative Signed-Distance Field (CSDF). Whenever a sampled collision distance satisfies $\|\mathbf{r} - \mathbf{c}\|^2 < (D_{\text{safe}} - d_{\text{coll}})^2$, ray tracing short-circuits in **~3 ns** (zero `sqrt()`, zero BVH traversal) while preserving **100% exact surface tracking** and bit-for-bit identical physics.
3. **Automatic Convex-Polytope Fast Path**
   Strictly convex CAD volumes ($\le 24$ unique planes) are automatically compiled into division-free AVX-512 FP64 half-space packets (`PlanePack8`).
4. **Pre-Compiled Flat Topology & $O(1)$ Global Volume Location**
   Leaf packets directly embed `surf_idx`, `next_vol_idx`, and unit normals, turning conformal surface crossings into a single register read with zero mutexes or virtual lookups.

---

## Quick Start

=== "Python Ray Tracing"

    ```python
    import aethermc

    # Load .h5m, .amc, or .stl automatically (zero MOAB/DAGMC)
    eng = aethermc.load("tokamak_blanket.h5m")
    print(eng.stats())

    vol = eng.find_volume([620.0, 0.0, 0.0])
    hit = eng.ray_fire(vol, [620.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    print(f"dist={hit.dist:.6f} cm, surf={hit.surf_idx}, next_vol={hit.next_vol_idx}")
    ```

=== "STL Assembly → OpenMC"

    ```python
    import openmc
    import aethermc

    eng = aethermc.from_stl(
        {"uo2": "fuel.stl", "zircaloy": "clad.stl", "water": "moderator.stl"},
        length_multiplier=0.1,  # convert mm -> cm
        auto_orient=True,
        auto_graveyard=True,
    )
    eng.export_amc("assembly.amc")

    univ = aethermc.AetherUniverse("assembly.amc")
    openmc.Geometry(univ).export_to_xml()
    ```

=== "OpenMC Direct `.h5m`"

    ```python
    import openmc
    import aethermc

    # Works directly with standard openmc.Geometry (zero MOAB/DAGMC)
    univ = aethermc.AetherUniverse("tokamak_blanket.h5m")
    openmc.Geometry(univ).export_to_xml()
    ```

---

## Where to Go Next

- **[Installation](installation.md)** — Install the standalone Python package, build `libaethermc`, or compile zero-MOAB OpenMC with native AetherMC support.
- **[Examples](examples/index.md)** — Runnable Python, `.stl`, fusion/fission OpenMC, hybrid CSG + CAD, and C API walkthroughs with verified outputs and cross-section visuals.
- **[Benchmarks](benchmarks.md)** — Explore raw ray-tracing speedups, watertightness torture tests, and full continuous-energy OpenMC results.

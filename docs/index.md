# AetherMC Documentation

**AetherMC** (*Adaptive Exact Topological Hierarchy with Explicit Radii*) is a standalone, zero-MOAB, zero-DAGMC, watertight CAD geometry engine built for high-performance Monte Carlo neutron and photon transport.

> **Documentation Pages:**
> **Home** | [Installation](installation.md) | [Benchmarks](benchmarks.md)

---

## Why AetherMC?

Traditional CAD-based Monte Carlo transport (such as MOAB DAGMC and Embree-backed Double-Down) treats ray tracing as an isolated black-box query that always finds the exact boundary distance — even when a particle collides deep inside a thick volume — and relies on heavy external mesh/ray-tracing stacks (MOAB, DAGMC, Embree, TBB).

AetherMC replaces the entire stack with a single, self-contained C++17 library (`libaethermc`) and Python package (`aethermc`) that:

- **Eliminates MOAB, DAGMC, and Embree**: loads `.h5m` files via pure HDF5, loads binary/ASCII `.stl` assemblies with automatic vertex welding and conformal shared-face stitching, and reads/writes compact `.amc` binary geometry containers.
- **Delivers up to 61× faster raw ray tracing than MOAB DAGMC (8.3× faster than Double-Down Embree 4.4)** and **6×–20× faster end-to-end OpenMC continuous-energy transport** while maintaining **0 missed rays** and **0 lost particles**.
- **Integrates natively with OpenMC** as a first-class `GeometryType::AETHER` (`<aether_universe>`) via a clean, out-of-source build against a pinned upstream `openmc-dev/openmc` submodule.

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

### Core Technical Pillars

1. **Watertight AVX-512 FP64 Woop-8 + Conservative BVH8**
   - Parallel binned-SAH binary BVH collapsed to an 8-wide BVH8 with strictly conservative FP32 slab bounds (`std::nextafter` + Ize 2013 slack) and specialized branchless `popcnt == 1/2` traversal.
   - Pre-oriented outward FP64 SoA leaf packets (`TriPack8`, 8 triangles/packet) evaluated simultaneously with strictly non-contracted IEEE-754 edge cross-products (`fp-contract=off`), guaranteeing **0 cracks on shared edges and vertices**.
2. **Physics–Geometry Co-Design (Collision-First Bounded Transport)**
   - Combines per-volume exact inscribed safe spheres/Z-cylinders with a per-volume-gated anisotropic $64^3$ Conservative Signed-Distance Field (CSDF).
   - When a sampled collision distance satisfies $\|\mathbf{r} - \mathbf{c}\|^2 < (D_{\text{safe}} - d_{\text{coll}})^2$, ray tracing short-circuits in **~3 ns** (zero `sqrt()`, zero BVH traversal) while keeping **100% exact surface tracking** and bit-for-bit identical physics.
3. **Automatic Convex-Polytope Fast Path**
   - Strictly convex CAD volumes ($\le 24$ unique planes) are automatically compiled into division-free AVX-512 FP64 half-space packets (`PlanePack8`).
4. **Pre-Compiled Flat Topology & $O(1)$ Global Volume Location**
   - Leaf packets directly embed `surf_idx`, `next_vol_idx`, and unit normals, turning conformal surface crossings into a single register read with zero mutexes or virtual lookups.

---

## Quick Start

### Standalone Python Ray Tracing

```python
import aethermc

# Load .h5m, .amc, or .stl automatically (zero MOAB/DAGMC)
eng = aethermc.load("tokamak_blanket.h5m")
print(eng.stats())

vol = eng.find_volume([620.0, 0.0, 0.0])
hit = eng.ray_fire(vol, [620.0, 0.0, 0.0], [1.0, 0.0, 0.0])
print(f"dist={hit.dist:.6f} cm, surf={hit.surf_idx}, next_vol={hit.next_vol_idx}")
```

### Multi-Part `.stl` Assembly to OpenMC (`<aether_universe>`)

```python
import aethermc

eng = aethermc.from_stl(
    {"uo2": "fuel.stl", "zircaloy": "clad.stl", "water": "moderator.stl"},
    length_multiplier=0.1,  # convert mm -> cm
    auto_orient=True,
    auto_graveyard=True,
)
eng.export_amc("assembly.amc")
```

```xml
<!-- geometry.xml for zero-MOAB OpenMC -->
<geometry>
  <aether_universe id="1" filename="assembly.amc" />
</geometry>
```

---

## Next Steps

- **[Installation Guide](installation.md)** — Install the Python package, build `libaethermc`, or compile OpenMC with native AetherMC support.
- **[Benchmarks & Verification](benchmarks.md)** — Full ray-tracing accuracy, watertightness torture tests, and continuous-energy OpenMC performance results.

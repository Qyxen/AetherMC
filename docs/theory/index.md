# Theory & Mathematical Foundations

Monte Carlo neutral-particle transport spends the majority of its wall-clock time answering two geometric queries for every flight segment:

1. **Distance-to-boundary (`ray_fire`)** inside a CAD volume $V$ bounded by triangulated surfaces $\partial V$, and
2. **Track-length mesh integration (`track_segments`)** across an unstructured tetrahedral tally mesh $\mathcal{T}$.

Conventional CAD transport engines (MOAB DAGMC, Double-Down, and XDG) treat geometry as a **black-box graphics ray tracer**: they fire unbounded rays ($t_{\max} = \infty$) against dense triangle soups regardless of nuclear cross sections, carry polygonalization chord-sagitta error on curved surfaces, and rely on heavy general-purpose mesh databases (MOAB / libMesh) for tetrahedral tallies.

**AetherMC** and **AetherMesh** rethink CAD neutronics from first principles through **physics–geometry co-design**, **per-surface analytic distillation**, **watertight SIMD triangle compression**, and **Morton-ordered cache-aligned tetrahedral walking**.

---

## Multi-Tier Query Hierarchy

Rather than routing every particle flight through a single generic triangle BVH, AetherMC dispatches each query through a **5-tier adaptive hierarchy** ordered from fastest ($O(1)$) to most general:

![Conventional CAD Ray Tracing vs. AetherMC 5-Tier Adaptive Dispatch](../assets/theory/pipeline_overview.svg)

| Tier | Mechanism | Typical Latency (1T) | Applicable Geometry | Key Property |
| --- | --- | --- | --- | --- |
| **1** | **Inscribed Primitives & $64^3$ CSDF** | **~3 ns** | Interior collisions ($d_{\text{coll}} < D_{\text{safe}}$) | Mathematically exact (0% false positives), zero `sqrt()` |
| **2** | **Convex Polytope (`PlanePack8`)** | **~12 ns** | Strictly convex volumes ($\le 48$ planes) | Division-free AVX-512 FP64 half-space exit solver |
| **3** | **Analytic Distillation (`Aether-ASD`)** | **~15–35 ns** | Spheres, Z-cylinders, axisymmetric SoR | Eliminates chord-sagitta bias ($0.0\text{ pcm}$ vs. CSG), up to $16.9\times$ less RAM |
| **4** | **Direct SIMD `QuadPack8` Scan** | **~25 ns** | Small volumes ($\le 16$ triangles) | Zero tree-traversal overhead |
| **5** | **Watertight `NC-BVH8` + `QuadPack8`** | **~65–110 ns** | Arbitrary freeform & non-convex CAD (e.g., stellarators) | Strictly non-contracted FP64 shared-edge antisymmetry (**0 / 60,000** misses) |

---

## Theory Chapters

<div class="grid cards" markdown>

-   :material-shield-star-outline:{ .lg .middle } **1 · CSDF Short-Circuiting & Convex Polytopes**

    ---

    Physics–geometry co-design, triangle-inequality proof of the ~3 ns CSDF short-circuit, inscribed safe primitives, and AVX-512 `PlanePack8` convex solving.

    [:octicons-arrow-right-24: Read Chapter 1](csdf_and_convex.md)

-   :material-chart-bell-curve-cumulative:{ .lg .middle } **2 · Analytic Surface Distillation (`Aether-ASD`)**

    ---

    Eliminating polygonal chord-sagitta volume and reflective-normal bias via 4-condition per-surface certification and L1-resident analytic BVH8 packets.

    [:octicons-arrow-right-24: Read Chapter 2](asd.md)

-   :material-vector-triangle:{ .lg .middle } **3 · Watertight `QuadPack8` & `NC-BVH8`**

    ---

    Shared-diagonal 16-triangle FP64 packets, bit-exact antisymmetric edge determinants (`fp-contract=off`), conservative ±4 ULP AABBs, and 0-byte normal cones.

    [:octicons-arrow-right-24: Read Chapter 3](bvh8_quadpack.md)

-   :material-cube-outline:{ .lg .middle } **4 · Unstructured Tet Tracking (`AetherMesh`)**

    ---

    30-bit Morton Z-order locality, Hot/Cold cache decomposition, branchless AVX2 4-plane exit stepping, software prefetching, and non-convex cavity re-entry.

    [:octicons-arrow-right-24: Read Chapter 4](aethermesh.md)

</div>

# Theory & Mathematical Foundations

Every Monte Carlo radiation-transport step asks one of two geometric questions:

1. **Where does this particle leave its current CAD cell?** (`ray_fire` across a volume $V$ bounded by surfaces $\partial V$)
2. **How much path length does this straight flight deposit in each mesh element?** (`track_segments` across an unstructured tetrahedral tally mesh $\mathcal{T}$)

Conventional CAD engines (MOAB DAGMC, Double-Down, XDG) treat radiation transport like graphics rendering: they fire an **unbounded ray** ($t_{\max} = \infty$) through a dense triangle tree first, sample physics *afterward*, and pay the cost of flat-triangle chord errors and pointer-heavy mesh databases on every single history.

**AetherMC** (surface CAD tracking) and **AetherMesh** (unstructured tetrahedral tallying) invert that pipeline so each geometric query executes the **cheapest mathematically exact test** sufficient to answer it.

---

## Five-Tier Adaptive Dispatch

When OpenMC (or a Python/C++ caller) advances a particle from $\mathbf{r}_0$ along unit direction $\mathbf{u}$, AetherMC evaluates the sampled physics collision distance $d_{\text{coll}}$ **first** and passes a tight distance bound $t_{\max}$ into a 5-tier cascade:

![Physics-Geometry Co-Design: Conventional CAD vs. AetherMC](../assets/theory/pipeline_overview.svg)

| Tier | Mechanism | Typical 1T Latency | When It Applies | Mathematical Idea |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **Safe-Distance Bounds** *(Inscribed Primitives & $64^3$ CSDF)* | **~3 ns** | Bounded step ($t_{\max} < \infty$) inside interior regions | Reverse triangle inequality certifies $\mathbf{r}_0 + t\mathbf{u}$ stays strictly inside $V$ without calling `sqrt()` or touching a BVH |
| **2** | **Convex Polytope Solver** *(`PlanePack8`)* | **~12 ns** | Strictly convex volumes ($\le 48$ planes) | Evaluates 8 half-space exit planes per AVX-512 FP64 cycle; minimum positive $t_i$ wins without triangle tests |
| **3** | **Analytic Distillation** *(Opt-in `Aether-ASD`)* | **~15–35 ns** | Certified spheres, arbitrary-axis cylinders/sectors, disks, and Z-revolutions | Replaces faceted chords with shared exact quadratic roots (`ASDBVH8`), removing chord-sagitta bias |
| **4** | **Direct Triangle Scan** *(`QuadPack8`)* | **~25 ns** | Small freeform volumes ($\le 16$ triangles) | Scans 1–2 cache-aligned SIMD packets directly with zero tree-traversal overhead |
| **5** | **Watertight `NC-BVH8`** *(`QuadPack8`)* | **~65–110 ns** | General non-convex CAD (tokamaks, stellarators, strict faceted mode) | Shared-diagonal 16-tri packets, non-contracted FP64 edge determinants, $\pm 4$ ULP bounds, and 2-normal cone culling |

!!! tip "Choosing Precision vs. Analytic Distillation"
    By default (`enable_analytic_surfaces = false`), AetherMC traces the **exact input triangles** (`Tier 1 → Tier 2 → Tier 4/5`) so faceted CAD geometries — such as hexagonal reactor ducts — preserve bit-exact polyhedral parity with DAGMC/XDG. Enabling `Aether-ASD` (`Config(enable_analytic_surfaces=True)` or `AETHERMC_ANALYTIC=1`) activates **Tier 3** on surfaces that strictly pass geometric, normal, overlap, and seam-closure certification.

---

## Theory Chapters

<div class="grid cards" markdown>

-   :material-shield-star-outline:{ .lg .middle } **1 · CSDF Short-Circuiting & Convex Polytopes**

    ---

    Physics-first ray bounding, the zero-`sqrt` safe-ball theorem with downward FP32 rounding, inscribed primitives, and AVX-512 `PlanePack8` exit solving.

    [:octicons-arrow-right-24: Read Chapter 1](csdf_and_convex.md)

-   :material-chart-bell-curve-cumulative:{ .lg .middle } **2 · Analytic Surface Distillation (`Aether-ASD`)**

    ---

    Centered Gauss-Newton fitting, arbitrary-axis barrels, split sectors, annular caps, seam-closure co-certification, and PR #11 overlap protection.

    [:octicons-arrow-right-24: Read Chapter 2](asd.md)

-   :material-vector-triangle:{ .lg .middle } **3 · Watertight `QuadPack8` & `NC-BVH8`**

    ---

    16-triangle shared-diagonal packets, non-contracted FP64 edge antisymmetry, $\pm 4$ ULP conservative AABBs, and two-normal cone subtree pruning.

    [:octicons-arrow-right-24: Read Chapter 3](bvh8_quadpack.md)

-   :material-cube-outline:{ .lg .middle } **4 · Unstructured Tet Tracking (`AetherMesh`)**

    ---

    30-bit Morton Z-order locality, Hot/Cold cache decomposition, branchless AVX2 4-plane exit stepping with L1 prefetching, and non-convex cavity re-entry.

    [:octicons-arrow-right-24: Read Chapter 4](aethermesh.md)

</div>
